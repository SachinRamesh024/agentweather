import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from pymongo.errors import DuplicateKeyError

from src.agents.forecast_agent import generate_forecast
from src.models.train import TARGETS, RAIN


MODULE = "src.agents.forecast_agent"


class ForecastAgentTests(unittest.TestCase):

    def setUp(self):
        self.hour = datetime(
            2026, 12, 11, 11,
            tzinfo=timezone.utc
        )

        self.now = self.hour + timedelta(
            hours=1,
            minutes=15
        )

        self.collection = MagicMock()
        self.collection.find_one.return_value = None

        self.db = {
            "forecasts": self.collection,
            "features": MagicMock()
        }

        columns = list(TARGETS.values())
        columns.append("rain_last24h")

        while len(columns) < 78:
            columns.append(
                f"feature_{len(columns)}"
            )

        self.raw = pd.DataFrame(
            1.0,
            index=pd.date_range(
                end=self.hour,
                periods=96,
                freq="h"
            ),
            columns=columns
        )

        self.raw["was_imputed"] = 0

        self.targets = list(TARGETS) + [RAIN]

        self.registry = MagicMock()

        self.registry.list_active.return_value = [
            {
                "_id": target,
                "version": target,
                "family": "naive_24h"
            }
            for target in self.targets
        ]

        self.registry.load.side_effect = (
            lambda version: (version, {})
        )

        self.mock_function(
            "completed_hour",
            return_value=self.hour
        )

        self.mock_function(
            "utc_now",
            return_value=self.now
        )

        self.load_rows = self.mock_function(
            "load_rows",
            return_value=self.raw
        )

        self.mock_function(
            "ModelRegistry",
            return_value=self.registry
        )

        self.mock_function(
            "unpack_model",
            side_effect=lambda payload: {
                "target": payload,
                "family": "naive_24h",
                "threshold": 0.23
            }
        )

        self.predict = self.mock_function(
            "predict_artifact",
            side_effect=self.prediction
        )

    def mock_function(self, name, **kwargs):
        patcher = patch(
            f"{MODULE}.{name}",
            **kwargs
        )

        mock = patcher.start()
        self.addCleanup(patcher.stop)

        return mock

    def prediction(self, artifact, raw, stamps):
        target = artifact["target"]

        if target == RAIN:
            return np.array([0.2])

        if target == "target_wind_dir_sin_24h":
            return np.array([0.0])

        return np.array([1.0])

    def test_dry_run(self):
        document, created = generate_forecast(
            self.db,
            save=False
        )

        self.assertFalse(created)
        self.assertEqual(len(document["predictions"]), 9)
        self.assertEqual(len(document["model_versions"]), 9)
        self.assertEqual(len(document["input_features"]), 78)
        self.assertEqual(len(document["baseline_predictions"]), 9)

        self.assertEqual(
            document["forecast_time"],
            self.hour + timedelta(hours=24)
        )

        self.assertAlmostEqual(
            document["lead_time_hours"],
            22.75
        )

        self.assertFalse(
            document["summary"]["rain_predicted"]
        )

        self.assertAlmostEqual(
            document["summary"]["wind_direction_10m"],
            0.0
        )

        self.collection.insert_one.assert_not_called()

    def test_save_forecast(self):
        document, created = generate_forecast(self.db)

        self.assertTrue(created)

        self.assertEqual(
            document["_id"],
            self.hour
        )

        self.collection.insert_one.assert_called_once_with(
            document
        )

    def test_existing_forecast(self):
        existing = {"_id": self.hour}

        self.collection.find_one.return_value = existing

        document, created = generate_forecast(self.db)

        self.assertFalse(created)
        self.assertEqual(document, existing)

        self.load_rows.assert_not_called()
        self.predict.assert_not_called()
        self.collection.insert_one.assert_not_called()

    def test_duplicate_insert(self):
        existing = {"_id": self.hour}

        self.collection.find_one.side_effect = [
            None,
            existing
        ]

        self.collection.insert_one.side_effect = (
            DuplicateKeyError("Duplicate forecast")
        )

        document, created = generate_forecast(self.db)

        self.assertFalse(created)
        self.assertEqual(document, existing)

    def test_missing_history(self):
        self.load_rows.return_value = pd.DataFrame()

        with self.assertRaises(RuntimeError):
            generate_forecast(self.db)

        self.collection.insert_one.assert_not_called()

    def test_stale_features(self):
        self.load_rows.return_value = self.raw.iloc[:-1]

        with self.assertRaises(RuntimeError):
            generate_forecast(self.db)

        self.collection.insert_one.assert_not_called()

    def test_incomplete_features(self):
        self.raw.loc[
            self.hour,
            "us_aqi"
        ] = np.nan

        with self.assertRaises(RuntimeError):
            generate_forecast(self.db)

        self.collection.insert_one.assert_not_called()

    def test_incomplete_model_set(self):
        self.registry.list_active.return_value = []

        with self.assertRaises(RuntimeError):
            generate_forecast(self.db)

        self.collection.insert_one.assert_not_called()

    def test_invalid_prediction(self):
        self.predict.side_effect = None

        self.predict.return_value = np.array(
            [np.nan]
        )

        with self.assertRaises(RuntimeError):
            generate_forecast(self.db)

        self.collection.insert_one.assert_not_called()

    def test_invalid_rain_score(self):
        def invalid_prediction(artifact, raw, stamps):
            if artifact["target"] == RAIN:
                return np.array([1.5])

            return np.array([1.0])

        self.predict.side_effect = invalid_prediction

        with self.assertRaises(RuntimeError):
            generate_forecast(self.db)

        self.collection.insert_one.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)