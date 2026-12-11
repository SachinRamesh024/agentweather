import unittest

from src.agents.alert_rules import (
    evaluate_hazards,
    overall_severity,
    template_messages,
    AUDIENCES,
    SEVERITY
)


class AlertRuleTests(unittest.TestCase):

    def setUp(self):
        self.summary = {
            "us_aqi": 50.0,
            "temperature_2m": 25.0,
            "relative_humidity_2m": 40.0,
            "uv_index": 2.0,
            "wind_speed_10m": 10.0,
            "wind_direction_10m": 180.0,
            "precipitation": 0.0,
            "rain_score": 0.1,
            "rain_threshold": 0.23,
            "rain_predicted": False
        }

    def check_hazard(self, field, value, metric, severity):
        summary = self.summary.copy()
        summary[field] = value

        hazards = evaluate_hazards(summary)

        matching = [
            hazard for hazard in hazards
            if hazard["metric"] == metric
        ]

        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["severity"], severity)

    def test_no_hazards(self):
        hazards = evaluate_hazards(self.summary)

        self.assertEqual(hazards, [])
        self.assertEqual(overall_severity(hazards), "none")

    def test_aqi_thresholds(self):
        for value, severity in [
            (101, "advisory"),
            (151, "warning"),
            (201, "severe")
        ]:
            with self.subTest(value=value):
                self.check_hazard(
                    "us_aqi", value, "us_aqi", severity
                )

    def test_temperature_thresholds(self):
        for value, severity in [
            (40, "warning"),
            (45, "severe")
        ]:
            with self.subTest(value=value):
                self.check_hazard(
                    "temperature_2m", value,
                    "temperature", severity
                )

    def test_uv_thresholds(self):
        for value, severity in [
            (6, "advisory"),
            (8, "warning"),
            (11, "severe")
        ]:
            with self.subTest(value=value):
                self.check_hazard(
                    "uv_index", value, "uv_index", severity
                )

    def test_wind_thresholds(self):
        for value, severity in [
            (25, "advisory"),
            (30, "severe")
        ]:
            with self.subTest(value=value):
                self.check_hazard(
                    "wind_speed_10m", value,
                    "wind_speed", severity
                )

    def test_precipitation_thresholds(self):
        for value, severity in [
            (2, "warning"),
            (5, "severe")
        ]:
            with self.subTest(value=value):
                self.check_hazard(
                    "precipitation", value,
                    "precipitation", severity
                )

    def test_humidity_advisory(self):
        self.summary["temperature_2m"] = 35
        self.summary["relative_humidity_2m"] = 60

        hazards = evaluate_hazards(self.summary)

        self.assertEqual(len(hazards), 1)
        self.assertEqual(hazards[0]["metric"], "humidity")
        self.assertEqual(hazards[0]["severity"], "advisory")

    def test_humidity_warning(self):
        self.summary["temperature_2m"] = 40
        self.summary["relative_humidity_2m"] = 70

        hazards = evaluate_hazards(self.summary)

        humidity = next(
            hazard for hazard in hazards
            if hazard["metric"] == "humidity"
        )

        self.assertEqual(humidity["severity"], "warning")

    def test_humidity_without_heat(self):
        self.summary["relative_humidity_2m"] = 95

        self.assertEqual(
            evaluate_hazards(self.summary), []
        )

    def test_rain_score_threshold(self):
        self.check_hazard(
            "rain_score", 0.23,
            "rain_probability", "advisory"
        )

    def test_below_thresholds(self):
        self.summary.update({
            "us_aqi": 100,
            "temperature_2m": 39.9,
            "relative_humidity_2m": 59.9,
            "uv_index": 5.9,
            "wind_speed_10m": 24.9,
            "precipitation": 1.9,
            "rain_score": 0.229
        })

        self.assertEqual(
            evaluate_hazards(self.summary), []
        )

    def test_multiple_hazards(self):
        self.summary.update({
            "us_aqi": 220,
            "temperature_2m": 45,
            "relative_humidity_2m": 75,
            "uv_index": 12,
            "wind_speed_10m": 35,
            "precipitation": 6,
            "rain_score": 0.8
        })

        hazards = evaluate_hazards(self.summary)

        self.assertEqual(len(hazards), 7)
        self.assertEqual(
            overall_severity(hazards), "severe"
        )

        scores = [
            SEVERITY[hazard["severity"]]
            for hazard in hazards
        ]

        self.assertEqual(
            scores, sorted(scores, reverse=True)
        )

    def test_audience_messages(self):
        self.summary["us_aqi"] = 160

        hazards = evaluate_hazards(self.summary)
        messages = template_messages(hazards)

        self.assertEqual(
            set(messages), set(AUDIENCES)
        )

        self.assertEqual(
            len(set(messages.values())), 3
        )

        for message in messages.values():
            self.assertIn("160.0", message)

    def test_no_hazard_messages(self):
        messages = template_messages([])

        self.assertEqual(
            set(messages), set(AUDIENCES)
        )

        for message in messages.values():
            self.assertIn("No configured hazard", message)

    def test_invalid_values(self):
        for field, value in [
            ("us_aqi", -1),
            ("temperature_2m", float("nan")),
            ("relative_humidity_2m", 101),
            ("uv_index", -1),
            ("wind_speed_10m", -5),
            ("precipitation", -1),
            ("rain_score", 1.5),
            ("rain_threshold", -0.1)
        ]:
            with self.subTest(field=field):
                summary = self.summary.copy()
                summary[field] = value

                with self.assertRaises(ValueError):
                    evaluate_hazards(summary)

    def test_missing_metric(self):
        del self.summary["us_aqi"]

        with self.assertRaises(KeyError):
            evaluate_hazards(self.summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)