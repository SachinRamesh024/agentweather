import copy
import unittest

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from src.models.train import RAIN

from src.agents.drift_performance import (
    evaluation_bounds,
    read_actual,
    evaluate_target,
    load_evaluation_data,
    evaluate_performance
)


class DriftPerformanceTests(unittest.TestCase):

    def setUp(self):
        self.target = "target_us_aqi_24h"

        self.hour = datetime(
            2026, 12, 11, 11,
            tzinfo=timezone.utc
        )

        self.as_of = self.hour + timedelta(hours=72)

        self.spec = {
            "version": "version-1",
            "family": "RandomForest",
            "run_id": "test-run",
            "validation": {
                "RMSE": 8.0
            }
        }

        self.rain_spec = {
            "version": "rain-version-1",
            "family": "LSTM",
            "run_id": "test-run",
            "validation": {
                "F1": 0.6
            },
            "threshold": 0.23
        }

        self.forecasts = []
        self.actuals = {}

        for i in range(48):
            hour = self.hour + timedelta(hours=i)

            forecast = {
                "_id": hour,
                "observation_time": hour,
                "forecast_time": (
                    hour + timedelta(hours=24)
                ),
                "issued_at": (
                    hour + timedelta(hours=1)
                ),
                "predictions": {
                    self.target: 105.0,
                    RAIN: 0.8 if i >= 38 else 0.1
                },
                "model_versions": {
                    self.target: {
                        "version": "version-1",
                        "family": "RandomForest"
                    },
                    RAIN: {
                        "version": "rain-version-1",
                        "family": "LSTM"
                    }
                },
                "summary": {
                    "rain_threshold": 0.23
                }
            }

            self.forecasts.append(forecast)

            self.actuals[hour] = {
                "time": hour,
                self.target: 100.0,
                RAIN: int(i >= 38)
            }

        self.forecast_collection = MagicMock()
        self.feature_collection = MagicMock()

        self.forecast_collection.find.return_value.sort.return_value = (
            self.forecasts
        )

        self.feature_collection.find.return_value = (
            list(self.actuals.values())
        )

        self.db = {
            "forecasts": self.forecast_collection,
            "features": self.feature_collection
        }

    def evaluate(self):
        return evaluate_target(
            self.target,
            self.spec,
            self.forecasts,
            self.actuals
        )

    def test_evaluation_window(self):
        start, end = evaluation_bounds(
            self.as_of
        )

        self.assertEqual(
            end - start,
            timedelta(hours=167)
        )

        self.assertEqual(end, self.as_of)

    def test_invalid_evaluation_time(self):
        cases = [
            self.as_of.replace(tzinfo=None),
            self.as_of + timedelta(minutes=5)
        ]

        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    evaluation_bounds(value)

    def test_read_actual(self):
        self.assertEqual(
            read_actual(
                {self.target: 100},
                self.target
            ),
            100.0
        )

        for row in [
            None,
            {},
            {self.target: None},
            {self.target: float("nan")},
            {self.target: float("inf")}
        ]:
            with self.subTest(row=row):
                self.assertIsNone(
                    read_actual(row, self.target)
                )

    def test_stable_regression(self):
        result = self.evaluate()

        self.assertEqual(
            result["sample_count"],
            48
        )

        self.assertAlmostEqual(
            result["score"],
            5.0
        )

        self.assertEqual(
            result["status"],
            "stable"
        )

    def test_regression_drift(self):
        for forecast in self.forecasts:
            forecast["predictions"][
                self.target
            ] = 120.0

        result = self.evaluate()

        self.assertAlmostEqual(
            result["score"],
            20.0
        )

        self.assertTrue(
            result["drift_detected"]
        )

    def test_old_model_versions_excluded(self):
        for forecast in self.forecasts[:10]:
            forecast["model_versions"][
                self.target
            ]["version"] = "old-version"

        result = self.evaluate()

        self.assertEqual(
            result["excluded_version"],
            10
        )

        self.assertEqual(
            result["sample_count"],
            38
        )

        self.assertEqual(
            result["status"],
            "insufficient_data"
        )

    def test_missing_actuals_excluded(self):
        self.actuals.pop(self.hour)

        self.actuals[
            self.hour + timedelta(hours=1)
        ][self.target] = None

        result = self.evaluate()

        self.assertEqual(
            result["missing_actual"],
            2
        )

        self.assertEqual(
            result["sample_count"],
            46
        )

        self.assertEqual(
            result["status"],
            "insufficient_data"
        )

    def test_no_forecasts(self):
        self.forecasts = []

        result = self.evaluate()

        self.assertEqual(
            result["sample_count"],
            0
        )

        self.assertIsNone(
            result["score"]
        )

        self.assertFalse(
            result["drift_detected"]
        )

    def test_invalid_prediction(self):
        self.forecasts[0]["predictions"][
            self.target
        ] = float("nan")

        with self.assertRaises(ValueError):
            self.evaluate()

    def test_model_family_mismatch(self):
        self.forecasts[0]["model_versions"][
            self.target
        ]["family"] = "Ridge"

        with self.assertRaises(ValueError):
            self.evaluate()

    def test_rain_classification(self):
        result = evaluate_target(
            RAIN,
            self.rain_spec,
            self.forecasts,
            self.actuals
        )

        self.assertAlmostEqual(
            result["score"],
            1.0
        )

        self.assertEqual(
            result["positive_samples"],
            10
        )

        self.assertEqual(
            result["negative_samples"],
            38
        )

        self.assertEqual(
            result["status"],
            "stable"
        )

    def test_rain_classification_drift(self):
        for forecast in self.forecasts:
            forecast["predictions"][RAIN] = 0.0

        result = evaluate_target(
            RAIN,
            self.rain_spec,
            self.forecasts,
            self.actuals
        )

        self.assertEqual(
            result["score"],
            0.0
        )

        self.assertTrue(
            result["drift_detected"]
        )

    def test_rain_threshold_mismatch(self):
        self.forecasts[0]["summary"][
            "rain_threshold"
        ] = 0.5

        with self.assertRaises(ValueError):
            evaluate_target(
                RAIN,
                self.rain_spec,
                self.forecasts,
                self.actuals
            )

    def test_load_evaluation_data(self):
        forecasts, actuals = load_evaluation_data(
            self.db,
            self.as_of
        )

        self.assertEqual(len(forecasts), 48)
        self.assertEqual(len(actuals), 48)

        start, end = evaluation_bounds(
            self.as_of
        )

        self.forecast_collection.find.assert_called_once_with({
            "forecast_time": {
                "$gte": start,
                "$lte": end
            }
        })

        query = (
            self.feature_collection.find.call_args.args[0]
        )

        self.assertEqual(
            query["time"]["$gte"],
            start - timedelta(hours=24)
        )

        self.assertEqual(
            query["time"]["$lte"],
            end - timedelta(hours=24)
        )

    def test_immature_forecast_rejected(self):
        forecast = copy.deepcopy(
            self.forecasts[0]
        )

        forecast["observation_time"] = self.as_of

        forecast["_id"] = self.as_of

        forecast["forecast_time"] = (
            self.as_of + timedelta(hours=24)
        )

        forecast["issued_at"] = (
            self.as_of + timedelta(hours=1)
        )

        self.forecast_collection.find.return_value.sort.return_value = [
            forecast
        ]

        with self.assertRaises(ValueError):
            load_evaluation_data(
                self.db,
                self.as_of
            )

    def test_invalid_forecast_horizon(self):
        self.forecasts[0]["forecast_time"] += (
            timedelta(hours=1)
        )

        with self.assertRaises(ValueError):
            load_evaluation_data(
                self.db,
                self.as_of
            )

    def test_late_forecast_rejected(self):
        self.forecasts[0]["issued_at"] = (
            self.forecasts[0]["forecast_time"]
        )

        with self.assertRaises(ValueError):
            load_evaluation_data(
                self.db,
                self.as_of
            )

    def test_duplicate_actuals_rejected(self):
        rows = list(self.actuals.values())

        rows.append(rows[0])

        self.feature_collection.find.return_value = rows

        with self.assertRaises(ValueError):
            load_evaluation_data(
                self.db,
                self.as_of
            )

    def test_empty_forecast_query(self):
        self.forecast_collection.find.return_value.sort.return_value = []

        forecasts, actuals = load_evaluation_data(
            self.db,
            self.as_of
        )

        self.assertEqual(forecasts, [])
        self.assertEqual(actuals, {})

        self.feature_collection.find.assert_not_called()

    @patch(
        "src.agents.drift_performance.load_performance_specs"
    )
    def test_complete_evaluation(self, load_specs):
        load_specs.return_value = {
            self.target: self.spec,
            RAIN: self.rain_spec
        }

        result = evaluate_performance(
            self.db,
            self.as_of
        )

        self.assertEqual(
            result["evaluated_models"],
            2
        )

        self.assertEqual(
            result["mature_forecasts"],
            48
        )

        self.assertEqual(
            result["significant_models"],
            []
        )

        self.assertEqual(
            len(result["results"]),
            2
        )

        self.forecast_collection.insert_one.assert_not_called()
        self.feature_collection.insert_one.assert_not_called()

    def test_significant_model_summary(self):
        for forecast in self.forecasts:
            forecast["predictions"][
                self.target
            ] = 125.0

        result = evaluate_performance(
            self.db,
            self.as_of,
            specs={
                self.target: self.spec,
                RAIN: self.rain_spec
            }
        )

        self.assertEqual(
            result["significant_models"],
            [self.target]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)