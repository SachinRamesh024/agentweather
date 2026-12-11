import copy
import json
import unittest
import requests

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from pymongo.errors import DuplicateKeyError

from src.agents.weather_report_agent import (
    local_time,
    wind_direction,
    build_report_options,
    validate_selection,
    render_report,
    generate_report
)


class WeatherReportTests(unittest.TestCase):

    def setUp(self):
        self.hour = datetime(
            2026, 12, 11, 11,
            tzinfo=timezone.utc
        )

        self.now = self.hour + timedelta(hours=2)
        self.target = self.hour + timedelta(hours=24)

        self.forecast = {
            "_id": self.hour,
            "observation_time": self.hour,
            "forecast_time": self.target,
            "issued_at": self.now,
            "rain_window_start": (
                self.hour + timedelta(hours=1)
            ),
            "rain_window_end": self.target,
            "predictions": {
                "target_us_aqi_24h": 111.9627,
                "target_temperature_2m_24h": 27.1483,
                "target_relative_humidity_2m_24h": 39.4409,
                "target_wind_speed_10m_24h": 7.2155,
                "target_uv_index_24h": 0.6924,
                "target_precipitation_24h": 0.00967,
                "target_wind_dir_sin_24h": 0.00729,
                "target_wind_dir_cos_24h": 0.59491,
                "target_rain_next24h": 0.01019
            },
            "summary": {
                "rain_threshold": 0.23
            }
        }

        self.alert = {
            "_id": self.hour,
            "forecast_id": self.hour,
            "forecast_time": self.target,
            "alert_triggered": True,
            "severity": "advisory",
            "hazard_count": 1,
            "hazards": [
                {
                    "metric": "us_aqi",
                    "severity": "advisory",
                    "value": 111.9627,
                    "threshold": 101,
                    "unit": "AQI",
                    "message":
                        "Unhealthy air quality for sensitive groups predicted"
                }
            ],
            "hazard_events": [
                {
                    "metric": "us_aqi",
                    "event": "new"
                }
            ],
            "messages": {
                "general_public":
                    "Reduce prolonged outdoor exertion.",
                "sensitive_groups":
                    "Limit strenuous outdoor activity.",
                "outdoor_workers":
                    "Take breaks in cleaner indoor air."
            }
        }

        self.collection = MagicMock()
        self.collection.find_one.return_value = None

        self.logs = MagicMock()

        self.db = {
            "weather_reports": self.collection,
            "agent_call_logs": self.logs
        }

        self.provider = {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "key": "test-key"
        }

        self.clock = patch(
            "src.agents.weather_report_agent.utc_now",
            return_value=self.now
        )

        self.clock_mock = self.clock.start()
        self.addCleanup(self.clock.stop)

    def options(self):
        return build_report_options(
            self.forecast,
            self.alert
        )

    def selection(self, index=0):
        return {
            section: index
            for section in self.options()
        }

    def mock_response(self, content):
        response = MagicMock()

        response.status_code = 200

        response.json.return_value = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": content
                    }
                }
            ]
        }

        return response

    def test_local_time(self):
        result = local_time(self.target)

        self.assertEqual(
            result,
            "12 December 2026, 04:00 PM PKT"
        )

    def test_wind_direction(self):
        cases = [
            (0, 1, "N (0.0 degrees)"),
            (1, 0, "E (90.0 degrees)"),
            (0, -1, "S (180.0 degrees)"),
            (-1, 0, "W (270.0 degrees)")
        ]

        for sin_value, cos_value, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    wind_direction(sin_value, cos_value),
                    expected
                )

    def test_undefined_wind_direction(self):
        self.assertEqual(
            wind_direction(0, 0),
            "Direction unavailable"
        )

    def test_complete_report(self):
        report = render_report(
            self.options(),
            self.selection(),
            self.alert
        )

        body = report["body"]

        expected = [
            "Hyderabad, Pakistan",
            "12 December 2026, 04:00 PM PKT",
            "112.0",
            "27.1 C",
            "39.4%",
            "7.2 km/h",
            "N (0.7 degrees)",
            "0.69",
            "0.010 mm",
            "0.230",
            "not a calibrated probability",
            "advisory",
            "General public:",
            "Sensitive groups:",
            "Outdoor workers:",
            "not an official weather warning"
        ]

        for value in expected:
            with self.subTest(value=value):
                self.assertIn(value, body)

        self.assertIn(
            "Unhealthy air quality",
            report["headline"]
        )

    def test_no_hazards(self):
        alert = copy.deepcopy(self.alert)

        alert["alert_triggered"] = False
        alert["severity"] = "none"
        alert["hazard_count"] = 0
        alert["hazards"] = []
        alert["hazard_events"] = []

        options = build_report_options(
            self.forecast,
            alert
        )

        report = render_report(
            options,
            {section: 0 for section in options},
            alert
        )

        self.assertIn(
            "No configured hazard thresholds",
            report["body"]
        )

        self.assertNotIn(
            "General public:",
            report["body"]
        )

    def test_positive_rain_prediction(self):
        self.forecast["predictions"][
            "target_rain_next24h"
        ] = 0.75

        report = render_report(
            self.options(),
            self.selection(),
            self.alert
        )

        self.assertIn(
            "The model predicts rain within this window.",
            report["body"]
        )

        self.assertIn(
            "not a calibrated probability",
            report["body"]
        )

    def test_nonfinite_prediction(self):
        self.forecast["predictions"][
            "target_us_aqi_24h"
        ] = float("nan")

        with self.assertRaises(ValueError):
            self.options()

    def test_invalid_rain_values(self):
        cases = [
            (-0.1, 0.23),
            (1.1, 0.23),
            (0.2, -0.1),
            (0.2, 1.1),
            (0.2, float("nan"))
        ]

        for score, threshold in cases:
            with self.subTest(
                score=score,
                threshold=threshold
            ):
                self.forecast["predictions"][
                    "target_rain_next24h"
                ] = score

                self.forecast["summary"][
                    "rain_threshold"
                ] = threshold

                with self.assertRaises(ValueError):
                    self.options()

    def test_valid_selection(self):
        selection = self.selection(1)

        result = validate_selection(
            json.dumps(selection),
            self.options()
        )

        self.assertEqual(result, selection)

    def test_invalid_selections(self):
        options = self.options()

        invalid = [
            "Invalid JSON",
            "[]",
            json.dumps({
                **self.selection(),
                "headline": -1
            }),
            json.dumps({
                **self.selection(),
                "headline": 2
            }),
            json.dumps({
                **self.selection(),
                "headline": "0"
            }),
            json.dumps({
                **self.selection(),
                "headline": [0]
            }),
            json.dumps({
                **self.selection(),
                "headline": True
            }),
            json.dumps({
                **self.selection(),
                "headline": 0.0
            }),
            json.dumps({
                **self.selection(),
                "unknown_section": 0
            }),
            json.dumps({
                "headline": 0
            })
        ]

        for response in invalid:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    validate_selection(
                        response,
                        options
                    )

    @patch(
        "src.agents.weather_report_agent.generate_text"
    )
    def test_template_dry_run(self, generate):
        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert,
            save=False,
            use_llm=False
        )

        self.assertFalse(created)

        self.assertEqual(
            document["message_source"],
            "template"
        )

        self.assertEqual(
            document["report_date"],
            "2026-12-11"
        )

        self.collection.insert_one.assert_not_called()
        generate.assert_not_called()

    def test_report_persistence(self):
        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert,
            save=True,
            use_llm=False
        )

        self.assertTrue(created)

        self.assertEqual(
            document["_id"],
            self.forecast["_id"]
        )

        self.assertEqual(
            document["forecast_id"],
            self.forecast["_id"]
        )

        self.assertEqual(
            document["alert_id"],
            self.alert["_id"]
        )

        self.assertEqual(
            document["forecast_time"],
            self.target
        )

        self.assertEqual(
            document["hazard_events"],
            self.alert["hazard_events"]
        )

        self.collection.insert_one.assert_called_once_with(
            document
        )

    @patch(
        "src.agents.weather_report_agent.generate_text"
    )
    def test_existing_report(self, generate):
        existing = {
            "_id": self.hour,
            "headline": "Existing weather report"
        }

        self.collection.find_one.return_value = existing

        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert,
            save=True,
            use_llm=True
        )

        self.assertFalse(created)
        self.assertEqual(document, existing)

        generate.assert_not_called()
        self.collection.insert_one.assert_not_called()

    def test_duplicate_insert(self):
        existing = {
            "_id": self.hour,
            "headline": "Existing weather report"
        }

        self.collection.find_one.side_effect = [
            None,
            existing
        ]

        self.collection.insert_one.side_effect = (
            DuplicateKeyError("Duplicate report")
        )

        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert
        )

        self.assertFalse(created)
        self.assertEqual(document, existing)

    def test_missing_inputs(self):
        cases = [
            (None, self.alert),
            (self.forecast, None)
        ]

        for forecast, alert in cases:
            with self.subTest(
                forecast_missing=forecast is None
            ):
                with self.assertRaises(RuntimeError):
                    generate_report(
                        self.db,
                        forecast,
                        alert
                    )

    def test_mismatched_inputs(self):
        for field in ["forecast_id", "forecast_time"]:
            with self.subTest(field=field):
                alert = copy.deepcopy(self.alert)

                alert[field] += timedelta(hours=1)

                with self.assertRaises(ValueError):
                    generate_report(
                        self.db,
                        self.forecast,
                        alert
                    )

        self.collection.insert_one.assert_not_called()

    def test_expired_forecast(self):
        self.clock_mock.return_value = self.target

        with self.assertRaises(RuntimeError):
            generate_report(
                self.db,
                self.forecast,
                self.alert
            )

        self.collection.insert_one.assert_not_called()

    def test_expiry_during_generation(self):
        self.clock_mock.side_effect = [
            self.now,
            self.target
        ]

        with self.assertRaises(RuntimeError):
            generate_report(
                self.db,
                self.forecast,
                self.alert
            )

        self.collection.insert_one.assert_not_called()

    @patch("src.agents.llm_service.call_provider")
    @patch("src.agents.llm_service.configured_providers")
    def test_valid_llm_response(self, providers, call):
        providers.return_value = [self.provider]

        selection = self.selection(1)

        call.return_value = self.mock_response(
            json.dumps(selection)
        )

        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert,
            save=False,
            use_llm=True
        )

        self.assertFalse(created)

        self.assertEqual(
            document["message_source"],
            "groq"
        )

        self.assertEqual(
            document["headline"],
            self.options()["headline"][1]
        )

        self.assertIn(
            "112.0",
            document["body"]
        )

        log = self.logs.insert_one.call_args.args[0]

        self.assertEqual(log["status"], "success")

        self.assertEqual(
            log["agent"],
            "weather_report"
        )

        self.assertEqual(
            log["forecast_id"],
            self.hour
        )

    @patch("src.agents.llm_service.call_provider")
    @patch("src.agents.llm_service.configured_providers")
    def test_invalid_llm_response(self, providers, call):
        providers.return_value = [self.provider]

        selection = self.selection()

        selection["conditions"] = (
            "AQI 112 indicates moderate air quality."
        )

        call.return_value = self.mock_response(
            json.dumps(selection)
        )

        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert,
            save=False,
            use_llm=True
        )

        self.assertFalse(created)

        self.assertEqual(
            document["message_source"],
            "template"
        )

        self.assertNotIn(
            "moderate air quality",
            document["body"]
        )

        self.assertIn(
            "Unhealthy air quality for sensitive groups",
            document["body"]
        )

        log = self.logs.insert_one.call_args.args[0]

        self.assertEqual(log["status"], "failed")

    @patch("src.agents.llm_service.call_provider")
    @patch("src.agents.llm_service.configured_providers")
    def test_llm_timeout_fallback(self, providers, call):
        providers.return_value = [self.provider]

        call.side_effect = requests.Timeout()

        document, created = generate_report(
            self.db,
            self.forecast,
            self.alert,
            save=True,
            use_llm=True
        )

        self.assertTrue(created)

        self.assertEqual(
            document["message_source"],
            "template"
        )

        self.collection.insert_one.assert_called_once_with(
            document
        )

        log = self.logs.insert_one.call_args.args[0]

        self.assertEqual(log["status"], "failed")
        self.assertEqual(log["error"], "Timeout")

    def test_database_failure(self):
        self.collection.insert_one.side_effect = (
            RuntimeError("Database unavailable")
        )

        with self.assertRaises(RuntimeError):
            generate_report(
                self.db,
                self.forecast,
                self.alert
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)