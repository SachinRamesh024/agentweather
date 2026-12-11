import unittest

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from src.agents.alert_events import (
    get_previous_assessment,
    detect_events
)

from src.agents.alert_agent import generate_alert


class AlertEventTests(unittest.TestCase):

    def setUp(self):
        self.hour = datetime(
            2026, 12, 11, 11,
            tzinfo=timezone.utc
        )

        self.previous_hour = (
            self.hour - timedelta(hours=1)
        )

        self.collection = MagicMock()

        self.collection.find_one.return_value = None
        self.collection.find.return_value = []

        self.db = {
            "alerts": self.collection
        }

    def hazard(
        self,
        metric="us_aqi",
        severity="advisory",
        value=112
    ):
        return {
            "metric": metric,
            "severity": severity,
            "value": value
        }

    def previous(self, hazards):
        return {
            "_id": self.previous_hour,
            "hazards": hazards
        }

    def test_first_assessment(self):
        result = detect_events(
            [self.hazard()],
            None
        )

        self.assertTrue(result["report_required"])

        self.assertFalse(
            result["previous_assessment_available"]
        )

        self.assertEqual(
            result["hazard_events"][0]["event"],
            "new"
        )

    def test_no_hazards(self):
        result = detect_events([], None)

        self.assertFalse(result["report_required"])
        self.assertEqual(result["hazard_events"], [])

    def test_new_hazard(self):
        result = detect_events(
            [self.hazard()],
            self.previous([])
        )

        self.assertTrue(result["report_required"])

        self.assertEqual(
            result["hazard_events"][0]["event"],
            "new"
        )

    def test_ongoing_hazard(self):
        result = detect_events(
            [self.hazard(value=120)],
            self.previous([self.hazard(value=112)])
        )

        self.assertFalse(result["report_required"])

        event = result["hazard_events"][0]

        self.assertEqual(event["event"], "ongoing")
        self.assertEqual(event["previous_value"], 112)
        self.assertEqual(event["current_value"], 120)

    def test_escalated_hazard(self):
        result = detect_events(
            [self.hazard(severity="warning", value=170)],
            self.previous([self.hazard()])
        )

        self.assertTrue(result["report_required"])

        event = result["hazard_events"][0]

        self.assertEqual(event["event"], "escalated")
        self.assertEqual(event["previous_severity"], "advisory")
        self.assertEqual(event["current_severity"], "warning")

    def test_de_escalated_hazard(self):
        result = detect_events(
            [self.hazard()],
            self.previous([
                self.hazard(severity="warning", value=170)
            ])
        )

        self.assertFalse(result["report_required"])

        self.assertEqual(
            result["hazard_events"][0]["event"],
            "de_escalated"
        )

    def test_cleared_hazard(self):
        result = detect_events(
            [],
            self.previous([self.hazard()])
        )

        self.assertFalse(result["report_required"])

        event = result["hazard_events"][0]

        self.assertEqual(event["event"], "cleared")
        self.assertIsNone(event["current_severity"])

    def test_new_hazard_with_existing_warning(self):
        aqi = self.hazard(
            severity="warning",
            value=170
        )

        uv = self.hazard(
            metric="uv_index",
            severity="advisory",
            value=7
        )

        result = detect_events(
            [aqi, uv],
            self.previous([aqi])
        )

        self.assertTrue(result["report_required"])

        events = {
            event["metric"]: event["event"]
            for event in result["hazard_events"]
        }

        self.assertEqual(events["us_aqi"], "ongoing")
        self.assertEqual(events["uv_index"], "new")

    def test_previous_hour_lookup(self):
        previous = self.previous([self.hazard()])

        self.collection.find.return_value = [previous]

        result = get_previous_assessment(
            self.collection,
            self.hour
        )

        self.assertEqual(result, previous)

        self.collection.find.assert_called_once_with(
            {"_id": self.previous_hour},
            limit=1
        )

    def test_missing_previous_hour(self):
        result = get_previous_assessment(
            self.collection,
            self.hour
        )

        self.assertIsNone(result)

    @patch("src.agents.alert_agent.generate_alert_messages")
    @patch("src.agents.alert_agent.evaluate_hazards")
    @patch("src.agents.alert_agent.utc_now")
    def test_agent_persists_events(
        self,
        clock,
        evaluate,
        messages
    ):
        clock.return_value = (
            self.hour + timedelta(hours=1)
        )

        evaluate.return_value = [
            self.hazard(
                severity="warning",
                value=170
            )
        ]

        messages.return_value = (
            {
                "general_public": "Public advice",
                "sensitive_groups": "Sensitive group advice",
                "outdoor_workers": "Worker advice"
            },
            "template"
        )

        self.collection.find.return_value = [
            self.previous([self.hazard()])
        ]

        forecast = {
            "_id": self.hour,
            "observation_time": self.hour,
            "forecast_time": (
                self.hour + timedelta(hours=24)
            ),
            "issued_at": (
                self.hour + timedelta(hours=1)
            ),
            "rain_window_start": (
                self.hour + timedelta(hours=1)
            ),
            "rain_window_end": (
                self.hour + timedelta(hours=24)
            ),
            "summary": {}
        }

        document, created = generate_alert(
            self.db,
            forecast,
            save=True,
            use_llm=False
        )

        self.assertTrue(created)
        self.assertTrue(document["report_required"])

        self.assertEqual(
            document["previous_assessment_id"],
            self.previous_hour
        )

        self.assertEqual(
            document["hazard_events"][0]["event"],
            "escalated"
        )

        self.collection.insert_one.assert_called_once_with(
            document
        )

    @patch("src.agents.alert_agent.generate_alert_messages")
    def test_existing_assessment_skips_processing(
        self,
        messages
    ):
        existing = {
            "_id": self.hour,
            "report_required": True
        }

        self.collection.find_one.return_value = existing

        forecast = {
            "_id": self.hour,
            "observation_time": self.hour,
            "forecast_time": (
                self.hour + timedelta(hours=24)
            )
        }

        document, created = generate_alert(
            self.db,
            forecast,
            save=True,
            use_llm=True
        )

        self.assertFalse(created)
        self.assertEqual(document, existing)

        self.collection.find.assert_not_called()
        self.collection.insert_one.assert_not_called()
        messages.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)