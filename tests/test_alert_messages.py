import json
import unittest

from unittest.mock import MagicMock, patch

from src.agents.alert_rules import AUDIENCES

from src.agents.alert_messages import (
    advice_options,
    build_options,
    default_selections,
    validate_selections,
    render_messages,
    generate_alert_messages
)


class AlertMessageTests(unittest.TestCase):

    def setUp(self):
        self.hazards = [
            {
                "metric": "us_aqi",
                "severity": "advisory",
                "value": 111.96,
                "threshold": 101,
                "unit": "AQI",
                "message":
                    "Unhealthy air quality for sensitive groups predicted"
            }
        ]

        self.options = build_options(self.hazards)

        self.selections = default_selections(
            self.options
        )

        self.collection = MagicMock()

        self.db = {
            "agent_call_logs": self.collection
        }

        self.provider = {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "key": "test-key"
        }

    def validate(self, selections):
        return validate_selections(
            json.dumps(selections),
            self.options
        )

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

    def test_valid_selections(self):
        result = self.validate(self.selections)

        self.assertEqual(result, self.selections)

    def test_alternative_recommendation(self):
        self.selections["general_public"]["us_aqi"] = (
            self.options["general_public"]["us_aqi"][1]
        )

        result = self.validate(self.selections)

        messages = render_messages(
            self.hazards, result
        )

        self.assertIn(
            self.options["general_public"]["us_aqi"][1],
            messages["general_public"]
        )

        self.assertIn(
            "112.0 AQI",
            messages["general_public"]
        )

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            validate_selections(
                "Invalid JSON",
                self.options
            )

    def test_missing_audience(self):
        del self.selections["outdoor_workers"]

        with self.assertRaises(ValueError):
            self.validate(self.selections)

    def test_extra_audience(self):
        self.selections["unknown_audience"] = {}

        with self.assertRaises(ValueError):
            self.validate(self.selections)

    def test_missing_hazard(self):
        del self.selections["general_public"]["us_aqi"]

        with self.assertRaises(ValueError):
            self.validate(self.selections)

    def test_extra_hazard(self):
        self.selections["general_public"]["temperature"] = (
            "Unexpected recommendation."
        )

        with self.assertRaises(ValueError):
            self.validate(self.selections)

    def test_unapproved_recommendation(self):
        self.selections["general_public"]["us_aqi"] = (
            "AQI 112 indicates moderate air quality."
        )

        with self.assertRaises(ValueError):
            self.validate(self.selections)

    def test_invalid_recommendation_type(self):
        self.selections["general_public"]["us_aqi"] = 123

        with self.assertRaises(ValueError):
            self.validate(self.selections)

    @patch("src.agents.alert_messages.generate_text")
    def test_no_hazards(self, generate):
        messages, source = generate_alert_messages(
            self.db,
            forecast_id="test-forecast",
            hazards=[],
            use_llm=True
        )

        self.assertEqual(source, "template")
        self.assertEqual(set(messages), set(AUDIENCES))

        generate.assert_not_called()

    @patch("src.agents.alert_messages.generate_text")
    def test_template_only(self, generate):
        messages, source = generate_alert_messages(
            self.db,
            forecast_id="test-forecast",
            hazards=self.hazards,
            use_llm=False
        )

        self.assertEqual(source, "template")
        self.assertEqual(set(messages), set(AUDIENCES))

        for message in messages.values():
            self.assertIn("112.0 AQI", message)

        generate.assert_not_called()

    @patch("src.agents.llm_service.call_provider")
    @patch("src.agents.llm_service.configured_providers")
    def test_valid_llm_response(self, providers, call):
        providers.return_value = [self.provider]

        self.selections["general_public"]["us_aqi"] = (
            self.options["general_public"]["us_aqi"][1]
        )

        call.return_value = self.mock_response(
            json.dumps(self.selections)
        )

        messages, source = generate_alert_messages(
            self.db,
            forecast_id="test-forecast",
            hazards=self.hazards,
            use_llm=True
        )

        self.assertEqual(source, "groq")

        self.assertIn(
            self.options["general_public"]["us_aqi"][1],
            messages["general_public"]
        )

        self.assertIn(
            "Unhealthy air quality for sensitive groups",
            messages["general_public"]
        )

        log = self.collection.insert_one.call_args.args[0]

        self.assertEqual(log["status"], "success")
        self.assertEqual(log["forecast_id"], "test-forecast")

    @patch("src.agents.llm_service.call_provider")
    @patch("src.agents.llm_service.configured_providers")
    def test_incorrect_llm_response(self, providers, call):
        providers.return_value = [self.provider]

        self.selections["general_public"]["us_aqi"] = (
            "AQI 112 indicates moderate air quality."
        )

        call.return_value = self.mock_response(
            json.dumps(self.selections)
        )

        messages, source = generate_alert_messages(
            self.db,
            forecast_id="test-forecast",
            hazards=self.hazards,
            use_llm=True
        )

        self.assertEqual(source, "template")

        self.assertNotIn(
            "moderate air quality",
            messages["general_public"]
        )

        self.assertIn(
            "Unhealthy air quality for sensitive groups",
            messages["general_public"]
        )

        log = self.collection.insert_one.call_args.args[0]

        self.assertEqual(log["status"], "failed")

        self.assertIn(
            "moderate air quality",
            log["response"]
        )

    def test_rain_score_description(self):
        hazards = [
            {
                "metric": "rain_probability",
                "severity": "advisory",
                "value": 0.35,
                "threshold": 0.23,
                "unit": "score",
                "message":
                    "Rain predicted within the forecast rain window"
            }
        ]

        options = build_options(hazards)

        messages = render_messages(
            hazards,
            default_selections(options)
        )

        for message in messages.values():
            self.assertIn("rain score 0.350", message)

            self.assertIn(
                "not a calibrated probability",
                message
            )

    def test_severe_aqi_recommendations(self):
        hazard = {
            "metric": "us_aqi",
            "severity": "severe",
            "value": 250,
            "threshold": 201,
            "unit": "AQI",
            "message":
                "Very unhealthy or worse air quality predicted"
        }

        options = advice_options(
            hazard, "sensitive_groups"
        )

        self.assertIn(
            "Avoid outdoor physical activity where possible.",
            options
        )

    def test_multiple_hazards(self):
        hazards = self.hazards + [
            {
                "metric": "uv_index",
                "severity": "warning",
                "value": 9,
                "threshold": 8,
                "unit": "UV index",
                "message":
                    "Very high ultraviolet exposure predicted"
            }
        ]

        options = build_options(hazards)

        selections = default_selections(options)

        validated = validate_selections(
            json.dumps(selections),
            options
        )

        messages = render_messages(
            hazards, validated
        )

        for message in messages.values():
            self.assertIn("112.0 AQI", message)
            self.assertIn("9.0 UV index", message)


if __name__ == "__main__":
    unittest.main(verbosity=2)