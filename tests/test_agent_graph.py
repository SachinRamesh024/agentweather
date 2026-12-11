import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from src.agents import agent_graph as graph
from src.agents import forecast_agent
from src.pipelines import hourly_pipeline


HOUR = datetime(2026, 12, 11, 18, tzinfo=timezone.utc)
NOW = HOUR + timedelta(hours=1, minutes=10)


class AgentGraphTests(unittest.TestCase):
    def setUp(self):
        self.db = {name: MagicMock() for name in (
            "pipeline_runs", "forecasts", "weather_reports",
            "drift_notifications", "retraining_requests"
        )}
        for collection in self.db.values():
            collection.find_one.return_value = None
        self.db["pipeline_runs"].find_one.return_value = {"status": "success"}
        self.forecast = {"_id": HOUR, "observation_time": HOUR, "summary": {}}
        self.alert = {"_id": HOUR, "observation_time": HOUR, "forecast_id": HOUR,
                      "report_required": False, "alert_triggered": False, "severity": "none"}
        self.drift = {"_id": HOUR, "observation_time": HOUR,
                      "decision": {"retraining_recommended": False}}
        self.report = {"_id": HOUR, "observation_time": HOUR,
                       "forecast_id": HOUR, "alert_id": HOUR}
        self.order = []
        self.mocks = {}
        for name, result in (
            ("generate_forecast", (self.forecast, True)),
            ("generate_alert", (self.alert, True)),
            ("run_drift", (self.drift, True)),
            ("handle_retraining", {"status": "not_recommended"}),
            ("generate_report", (self.report, True))
        ):
            def effect(*args, _name=name, _result=result, **kwargs):
                self.order.append(_name)
                return _result
            p = patch.object(graph, name, side_effect=effect)
            self.mocks[name] = p.start()
            self.addCleanup(p.stop)
        for name, value in (("utc_now", NOW), ("completed_hour", HOUR)):
            p = patch.object(graph, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def run_graph(self, **kwargs):
        return graph.run_graph(self.db, HOUR, **kwargs)

    def test_daily_report(self):
        state, progress = self.run_graph()
        self.assertEqual(self.order, ["generate_forecast", "generate_alert", "run_drift",
                                     "handle_retraining", "generate_report"])
        self.assertEqual(state["report_reasons"], ["daily_report"])
        self.assertEqual(state["report"], self.report)
        self.assertEqual(progress["status"], "success")

    def test_skip_report(self):
        self.db["weather_reports"].find_one.side_effect = [{"report_date": "2026-12-12"}, None]
        state, progress = self.run_graph()
        self.assertNotIn("report", state)
        self.assertEqual(progress["report_status"], "skipped")
        self.mocks["generate_report"].assert_not_called()

    def test_new_alert_report(self):
        self.alert["report_required"] = True
        self.db["weather_reports"].find_one.side_effect = [{"report_date": "2026-12-12"}, None]
        state, _ = self.run_graph()
        self.assertEqual(state["report_reasons"], ["new_or_escalated_alert"])
        self.assertIn("report", state)

    def test_both_report_reasons(self):
        self.alert["report_required"] = True
        state, _ = self.run_graph()
        self.assertEqual(state["report_reasons"], ["new_or_escalated_alert", "daily_report"])
        self.mocks["generate_report"].assert_called_once()

    def test_existing_report_reused(self):
        self.db["weather_reports"].find_one.return_value = self.report
        self.mocks["generate_report"].side_effect = None
        self.mocks["generate_report"].return_value = (self.report, False)
        state, progress = self.run_graph(save=True)
        self.assertEqual(state["report_reasons"], ["existing_report"])
        self.assertEqual(progress["report_status"], "reused")

    def test_dry_run_no_writes_or_llm(self):
        self.drift["decision"]["retraining_recommended"] = True
        self.run_graph()
        for collection in self.db.values():
            collection.update_one.assert_not_called()
            collection.insert_one.assert_not_called()
        self.mocks["generate_forecast"].assert_called_once_with(self.db, save=False, observation_time=HOUR)
        self.mocks["generate_alert"].assert_called_once_with(self.db, self.forecast, save=False, use_llm=False)
        self.mocks["run_drift"].assert_called_once_with(self.db, HOUR, save=False)
        self.mocks["handle_retraining"].assert_called_once_with(self.db, self.drift, save=False, token="")
        self.mocks["generate_report"].assert_called_once_with(self.db, self.forecast, self.alert, save=False, use_llm=False)

    def test_persist_state(self):
        _, progress = self.run_graph(save=True, use_llm=True)
        self.assertEqual(progress["forecast_id"], HOUR)
        self.assertEqual(progress["alert_id"], HOUR)
        self.assertEqual(progress["drift_id"], HOUR)
        self.assertEqual(progress["report_id"], HOUR)
        self.db["forecasts"].update_one.assert_called_with({"_id": HOUR}, {"$set": {"graph_state": progress}})
        self.db["pipeline_runs"].update_one.assert_called_with({"hour": HOUR}, {"$set": {"agent_graph": progress}})
        self.mocks["generate_alert"].assert_called_once_with(self.db, self.forecast, save=True, use_llm=True)
        self.mocks["handle_retraining"].assert_called_once_with(self.db, self.drift, save=False, token="")

    def test_dispatch_and_notification(self):
        self.drift["decision"]["retraining_recommended"] = True
        self.mocks["handle_retraining"].side_effect = None
        self.mocks["handle_retraining"].return_value = {"status": "dispatched"}
        _, progress = self.run_graph(save=True, dispatch=True)
        self.mocks["handle_retraining"].assert_called_once_with(self.db, self.drift, save=True)
        self.assertEqual(progress["retraining_status"], "dispatched")
        self.db["drift_notifications"].update_one.assert_called_once()
        args, kwargs = self.db["drift_notifications"].update_one.call_args
        self.assertEqual(args[0], {"_id": HOUR})
        self.assertTrue(kwargs["upsert"])
        self.assertIn("$setOnInsert", args[1])

    def test_reuse_dispatch_result(self):
        self.db["retraining_requests"].find_one.return_value = {"status": "dispatched"}
        _, progress = self.run_graph(save=True)
        self.mocks["handle_retraining"].assert_not_called()
        self.assertEqual(progress["retraining_status"], "dispatched")

    def test_missing_ingestion(self):
        self.db["pipeline_runs"].find_one.return_value = None
        with self.assertRaises(RuntimeError):
            self.run_graph()
        self.assertEqual(self.order, [])

    def test_future_hour(self):
        with self.assertRaises(ValueError):
            graph.run_graph(self.db, HOUR + timedelta(hours=1))

    def test_unsafe_dry_run(self):
        for options in ({"dispatch": True}, {"use_llm": True}):
            with self.assertRaises(ValueError):
                self.run_graph(**options)
        self.assertEqual(self.order, [])

    def test_link_mismatch(self):
        self.alert["forecast_id"] = HOUR - timedelta(hours=1)
        with self.assertRaises(ValueError):
            self.run_graph(save=True)
        self.mocks["run_drift"].assert_not_called()
        saved = self.db["forecasts"].update_one.call_args.args[1]["$set"]["graph_state"]
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["stage"], "alert")

    def test_failure_logged(self):
        self.mocks["run_drift"].side_effect = RuntimeError("test failure")
        with self.assertRaises(RuntimeError):
            self.run_graph(save=True)
        saved = self.db["pipeline_runs"].update_one.call_args.args[1]["$set"]["agent_graph"]
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["stage"], "drift")
        self.assertEqual(saved["error"], "RuntimeError")
        self.mocks["generate_report"].assert_not_called()


class HourPinTests(unittest.TestCase):
    def test_ingestion_returns_pinned_hour(self):
        client = MagicMock()
        db = {name: MagicMock() for name in ("pipeline_runs", "features")}
        db["pipeline_runs"].find_one.return_value = None
        with patch.object(hourly_pipeline, "connect", return_value=(client, db)), \
             patch.object(hourly_pipeline, "completed_hour", return_value=HOUR), \
             patch.object(hourly_pipeline, "run") as ingest, \
             patch.object(hourly_pipeline, "check_latest_data") as check:
            db["features"].find_one.return_value = None
            self.assertEqual(hourly_pipeline.main(), HOUR)
            ingest.assert_called_once_with(end=HOUR)
            check.assert_called_once_with(db, HOUR)
        client.close.assert_called_once()

    def test_ingestion_skip_returns_hour(self):
        client = MagicMock()
        db = {name: MagicMock() for name in ("pipeline_runs", "features")}
        db["pipeline_runs"].find_one.return_value = {"status": "success"}
        db["features"].find_one.return_value = None
        with patch.object(hourly_pipeline, "connect", return_value=(client, db)), \
             patch.object(hourly_pipeline, "completed_hour", return_value=HOUR), \
             patch.object(hourly_pipeline, "run") as ingest, \
             patch.object(hourly_pipeline, "check_latest_data") as check:
            self.assertEqual(hourly_pipeline.main(), HOUR)
            ingest.assert_not_called()
            check.assert_called_once_with(db, HOUR)

    def test_forecast_uses_explicit_hour(self):
        db = {"forecasts": MagicMock()}
        db["forecasts"].find_one.return_value = {"_id": HOUR}
        with patch.object(forecast_agent, "completed_hour", return_value=HOUR + timedelta(hours=1)):
            result, created = forecast_agent.generate_forecast(db, observation_time=HOUR)
        self.assertEqual(result["_id"], HOUR)
        self.assertFalse(created)
        db["forecasts"].find_one.assert_called_once_with({"_id": HOUR})

    def test_forecast_rejects_future_hour(self):
        with patch.object(forecast_agent, "completed_hour", return_value=HOUR):
            with self.assertRaises(ValueError):
                forecast_agent.generate_forecast({}, observation_time=HOUR + timedelta(hours=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
