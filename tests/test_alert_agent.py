import unittest

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from pymongo.errors import DuplicateKeyError

from src.agents.alert_agent import generate_alert
from src.agents.alert_rules import AUDIENCES, RULE_VERSION


class AlertAgentTests(unittest.TestCase):

    def setUp(self):
        self.hour = datetime(
            2026, 12, 11, 11,
            tzinfo=timezone.utc
        )

        self.now = self.hour + timedelta(
            hours=1,
            minutes=30
        )

        self.collection = MagicMock()
        self.collection.find_one.return_value = None

        self.db = {
            "alerts": self.collection
        }

        self.forecast = {
            "_id": self.hour,
            "observation_time": self.hour,
            "forecast_time": self.hour + timedelta(hours=24),
            "issued_at": self.now,
            "rain_window_start": self.hour + timedelta(hours=1),
            "rain_window_end": self.hour + timedelta(hours=24),
            "summary": {
                "us_aqi": 112.0,
                "temperature_2m": 27.0,
                "relative_humidity_2m": 40.0,
                "uv_index": 0.7,
                "wind_speed_10m": 7.2,
                "wind_direction_10m": 0.7,
                "precipitation": 0.01,
                "rain_score": 0.01,
                "rain_threshold": 0.23,
                "rain_predicted": False
            }
        }

        patcher = patch(
            "src.agents.alert_agent.utc_now",
            return_value=self.now
        )

        self.clock = patcher.start()
        self.addCleanup(patcher.stop)

    def test_dry_run(self):
        document, created = generate_alert(
            self.db,
            self.forecast,
            save=False
        )

        self.assertFalse(created)
        self.assertTrue(document["alert_triggered"])
        self.assertEqual(document["severity"], "advisory")
        self.assertEqual(document["hazard_count"], 1)
        self.assertEqual(document["message_source"], "template")
        self.assertEqual(document["rule_version"], RULE_VERSION)

        self.collection.insert_one.assert_not_called()

    def test_save_alert(self):
        document, created = generate_alert(
            self.db,
            self.forecast
        )

        self.assertTrue(created)
        self.assertEqual(document["_id"], self.hour)

        self.collection.insert_one.assert_called_once_with(
            document
        )

    def test_existing_alert(self):
        existing = {"_id": self.hour}

        self.collection.find_one.return_value = existing

        document, created = generate_alert(
            self.db,
            self.forecast
        )

        self.assertFalse(created)
        self.assertEqual(document, existing)

        self.collection.insert_one.assert_not_called()

    def test_duplicate_insert(self):
        existing = {"_id": self.hour}

        self.collection.find_one.side_effect = [
            None,
            existing
        ]

        self.collection.insert_one.side_effect = (
            DuplicateKeyError("Duplicate alert")
        )

        document, created = generate_alert(
            self.db,
            self.forecast
        )

        self.assertFalse(created)
        self.assertEqual(document, existing)

    def test_no_hazards(self):
        self.forecast["summary"]["us_aqi"] = 50

        document, created = generate_alert(
            self.db,
            self.forecast
        )

        self.assertTrue(created)
        self.assertFalse(document["alert_triggered"])
        self.assertEqual(document["severity"], "none")
        self.assertEqual(document["hazard_count"], 0)
        self.assertEqual(document["hazards"], [])

        self.collection.insert_one.assert_called_once()

    def test_multiple_hazards(self):
        self.forecast["summary"].update({
            "us_aqi": 220,
            "temperature_2m": 45,
            "relative_humidity_2m": 75,
            "uv_index": 12,
            "wind_speed_10m": 35,
            "precipitation": 6,
            "rain_score": 0.8
        })

        document, created = generate_alert(
            self.db,
            self.forecast,
            save=False
        )

        self.assertFalse(created)
        self.assertTrue(document["alert_triggered"])
        self.assertEqual(document["severity"], "severe")
        self.assertEqual(document["hazard_count"], 7)

    def test_audience_messages(self):
        document, _ = generate_alert(
            self.db,
            self.forecast,
            save=False
        )

        messages = document["messages"]

        self.assertEqual(set(messages), set(AUDIENCES))
        self.assertEqual(len(set(messages.values())), 3)

    def test_missing_forecast(self):
        with self.assertRaises(RuntimeError):
            generate_alert(self.db, None)

        self.collection.insert_one.assert_not_called()

    def test_expired_forecast(self):
        self.clock.return_value = self.hour + timedelta(
            hours=24
        )

        with self.assertRaises(RuntimeError):
            generate_alert(self.db, self.forecast)

        self.collection.insert_one.assert_not_called()

    def test_invalid_forecast(self):
        self.forecast["summary"]["us_aqi"] = float("nan")

        with self.assertRaises(ValueError):
            generate_alert(self.db, self.forecast)

        self.collection.insert_one.assert_not_called()

    def test_forecast_linkage(self):
        document, _ = generate_alert(
            self.db,
            self.forecast,
            save=False
        )

        self.assertEqual(
            document["forecast_id"],
            self.forecast["_id"]
        )

        self.assertEqual(
            document["forecast_time"],
            self.forecast["forecast_time"]
        )

        self.assertEqual(
            document["forecast_issued_at"],
            self.forecast["issued_at"]
        )

        self.assertEqual(
            document["created_at"],
            self.now
        )

    def test_database_failure(self):
        self.collection.insert_one.side_effect = (
            RuntimeError("Database unavailable")
        )

        with self.assertRaises(RuntimeError):
            generate_alert(self.db, self.forecast)

    def test_unresolved_duplicate(self):
        self.collection.insert_one.side_effect = (
            DuplicateKeyError("Duplicate alert")
        )

        with self.assertRaises(DuplicateKeyError):
            generate_alert(self.db, self.forecast)


if __name__ == "__main__":
    unittest.main(verbosity=2)