import unittest

from unittest.mock import MagicMock, patch

import requests

from src.agents.llm_service import generate_text


class LLMServiceTests(unittest.TestCase):

    def setUp(self):
        self.collection = MagicMock()

        self.db = {
            "agent_call_logs": self.collection
        }

        self.groq = {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "key": "test-key"
        }

        self.gemini = {
            "provider": "gemini",
            "model": "test-model",
            "key": "test-key"
        }

        self.prompt = "Generate a weather advisory."

        self.fallback = "Template advisory."

        provider_patcher = patch(
            "src.agents.llm_service.configured_providers",
            return_value=[self.groq]
        )

        self.providers = provider_patcher.start()
        self.addCleanup(provider_patcher.stop)

        call_patcher = patch(
            "src.agents.llm_service.call_provider"
        )

        self.call = call_patcher.start()
        self.addCleanup(call_patcher.stop)

    def groq_response(
        self,
        content="Forecast advisory.",
        finish_reason="stop"
    ):
        response = MagicMock()

        response.status_code = 200

        response.json.return_value = {
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {
                        "content": content
                    }
                }
            ]
        }

        return response

    def gemini_response(self):
        response = MagicMock()

        response.status_code = 200

        response.json.return_value = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {
                                "text": "Secondary advisory."
                            }
                        ]
                    }
                }
            ]
        }

        return response

    def generate(self, **kwargs):
        return generate_text(
            self.db,
            agent="alert",
            prompt=self.prompt,
            fallback=self.fallback,
            **kwargs
        )

    def latest_log(self):
        return self.collection.insert_one.call_args.args[0]

    def test_successful_response(self):
        self.call.return_value = self.groq_response()

        result, source = self.generate()

        self.assertEqual(result, "Forecast advisory.")
        self.assertEqual(source, "groq")

        log = self.latest_log()

        self.assertEqual(log["status"], "success")
        self.assertEqual(log["http_status"], 200)
        self.assertEqual(log["prompt"], self.prompt)
        self.assertEqual(log["response"], result)
        self.assertIsNone(log["error"])
        self.assertGreaterEqual(log["latency_ms"], 0)
        self.assertNotIn("key", log)

    def test_timeout(self):
        self.call.side_effect = requests.Timeout()

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")
        self.assertEqual(self.latest_log()["status"], "failed")
        self.assertEqual(self.latest_log()["error"], "Timeout")

    def test_rate_limit(self):
        response = MagicMock()

        response.status_code = 429

        response.raise_for_status.side_effect = (
            requests.HTTPError("Rate limit")
        )

        self.call.return_value = response

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")
        self.assertEqual(self.latest_log()["http_status"], 429)
        self.assertEqual(self.latest_log()["error"], "HTTP 429")

    def test_connection_failure(self):
        self.call.side_effect = requests.ConnectionError()

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")

        self.assertEqual(
            self.latest_log()["error"],
            "ConnectionError"
        )

    def test_invalid_json(self):
        response = MagicMock()

        response.status_code = 200

        response.json.side_effect = ValueError(
            "Invalid JSON"
        )

        self.call.return_value = response

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")
        self.assertEqual(self.latest_log()["status"], "failed")

    def test_incomplete_response(self):
        self.call.return_value = self.groq_response(
            finish_reason="length"
        )

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")
        self.assertEqual(self.latest_log()["status"], "failed")

    def test_empty_response(self):
        self.call.return_value = self.groq_response(
            content="   "
        )

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")
        self.assertEqual(self.latest_log()["status"], "failed")

    def test_validator_rejects_response(self):
        incorrect = "AQI 112 indicates moderate air quality."

        self.call.return_value = self.groq_response(
            content=incorrect
        )

        validator = MagicMock(return_value=None)

        result, source = self.generate(
            validator=validator
        )

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")

        validator.assert_called_once_with(incorrect)

        log = self.latest_log()

        self.assertEqual(log["status"], "failed")
        self.assertEqual(log["response"], incorrect)

    def test_validator_accepts_response(self):
        self.call.return_value = self.groq_response()

        validated = {
            "message": "Validated advisory."
        }

        validator = MagicMock(return_value=validated)

        result, source = self.generate(
            validator=validator
        )

        self.assertEqual(result, validated)
        self.assertEqual(source, "groq")
        self.assertEqual(self.latest_log()["status"], "success")

    def test_secondary_provider(self):
        self.providers.return_value = [
            self.groq,
            self.gemini
        ]

        self.call.side_effect = [
            requests.Timeout(),
            self.gemini_response()
        ]

        result, source = self.generate()

        self.assertEqual(result, "Secondary advisory.")
        self.assertEqual(source, "gemini")
        self.assertEqual(self.collection.insert_one.call_count, 2)

        logs = [
            call.args[0]
            for call in self.collection.insert_one.call_args_list
        ]

        self.assertEqual(logs[0]["status"], "failed")
        self.assertEqual(logs[1]["status"], "success")

    def test_all_providers_fail(self):
        self.providers.return_value = [
            self.groq,
            self.gemini
        ]

        self.call.side_effect = [
            requests.Timeout(),
            requests.ConnectionError()
        ]

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")
        self.assertEqual(self.collection.insert_one.call_count, 2)

    def test_no_configured_providers(self):
        self.providers.return_value = []

        result, source = self.generate()

        self.assertEqual(result, self.fallback)
        self.assertEqual(source, "template")

        self.call.assert_not_called()
        self.collection.insert_one.assert_not_called()

    def test_logging_disabled(self):
        self.call.return_value = self.groq_response()

        result, source = self.generate(
            log_calls=False
        )

        self.assertEqual(source, "groq")
        self.assertEqual(result, "Forecast advisory.")

        self.collection.insert_one.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)