import copy
import unittest

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np

from pymongo.errors import DuplicateKeyError

from src.agents.drift_metrics import (
    DRIFT_VERSION,
    build_psi_reference
)

from src.agents.drift_agent import (
    assess_recent_data,
    decide_action,
    run_drift
)


class DriftAgentTests(unittest.TestCase):

    def setUp(self):
        self.hour = datetime(
            2026, 12, 11, 15,
            tzinfo=timezone.utc
        )

        self.features = [
            "us_aqi",
            "temperature_2m",
            "month",
            "us_aqi_lag1h"
        ]

        self.reference = {
            "_id": "run-1:1.0",
            "features": self.features,
            "distributions": {
                feature: build_psi_reference(
                    np.arange(168)
                )
                for feature in self.features
            }
        }

        self.references = {
            "run-1": self.reference
        }

        self.rows = [
            {
                feature: float(i)
                for feature in self.features
            }
            for i in range(168)
        ]

        self.collection = MagicMock()
        self.collection.find_one.return_value = None

        self.db = {
            "drift_logs": self.collection
        }

        self.specs = {
            "target_us_aqi_24h": {
                "version": "model-1",
                "family": "RandomForest",
                "run_id": "run-1",
                "validation": {
                    "RMSE": 8.0
                }
            }
        }

        self.model_result = {
            "metric": "target_us_aqi_24h",
            "model_version": "model-1",
            "method": "RMSE",
            "sample_count": 48,
            "score": 15.0,
            "status": "significant",
            "drift_detected": True,
            "trigger_eligible": True
        }

    def shifted_data(self, features):
        rows = copy.deepcopy(self.rows)

        for row in rows:
            for feature in features:
                row[feature] += 500

        return assess_recent_data(
            self.references,
            rows
        )

    def history(self, data, models):
        return [
            {
                "_id": (
                    self.hour
                    - timedelta(hours=offset)
                ),
                "drift_version": DRIFT_VERSION,
                "data_results": copy.deepcopy(data),
                "model_results": copy.deepcopy(models)
            }
            for offset in [1, 2]
        ]

    def test_stable_data(self):
        results = assess_recent_data(
            self.references,
            self.rows
        )

        self.assertEqual(len(results), 4)

        for result in results:
            self.assertEqual(
                result["status"],
                "stable"
            )

    def test_missing_feature_values(self):
        self.rows[0]["us_aqi"] = None

        results = assess_recent_data(
            self.references,
            self.rows
        )

        aqi = results[0]

        self.assertEqual(
            aqi["sample_count"],
            167
        )

        self.assertEqual(
            aqi["missing_values"],
            1
        )

        self.assertEqual(
            aqi["status"],
            "insufficient_data"
        )

    def test_calendar_and_derived_features_excluded(self):
        results = self.shifted_data([
            "month",
            "us_aqi_lag1h"
        ])

        for result in results:
            if result["metric"] in [
                "month",
                "us_aqi_lag1h"
            ]:
                self.assertTrue(
                    result["drift_detected"]
                )

                self.assertFalse(
                    result["trigger_eligible"]
                )

        decision = decide_action(
            self.hour,
            results,
            [],
            self.history(results, [])
        )

        self.assertFalse(
            decision["retraining_recommended"]
        )

    def test_new_drift_not_immediate_retraining(self):
        results = self.shifted_data([
            "us_aqi",
            "temperature_2m"
        ])

        decision = decide_action(
            self.hour,
            results,
            [],
            []
        )

        self.assertEqual(
            decision["action"],
            "monitor_persistence"
        )

        self.assertFalse(
            decision["retraining_recommended"]
        )

    def test_persistent_data_drift(self):
        results = self.shifted_data([
            "us_aqi",
            "temperature_2m"
        ])

        decision = decide_action(
            self.hour,
            results,
            [],
            self.history(results, [])
        )

        self.assertTrue(
            decision["retraining_recommended"]
        )

        self.assertEqual(
            decision["action"],
            "recommend_retraining"
        )

    def test_single_feature_not_sufficient(self):
        results = self.shifted_data([
            "us_aqi"
        ])

        decision = decide_action(
            self.hour,
            results,
            [],
            self.history(results, [])
        )

        self.assertFalse(
            decision["retraining_recommended"]
        )

    def test_missing_hour_breaks_persistence(self):
        results = self.shifted_data([
            "us_aqi",
            "temperature_2m"
        ])

        previous = self.history(
            results,
            []
        )

        previous.pop(0)

        decision = decide_action(
            self.hour,
            results,
            [],
            previous
        )

        self.assertFalse(
            decision["retraining_recommended"]
        )

    def test_different_references_not_combined(self):
        results = self.shifted_data([
            "us_aqi",
            "temperature_2m"
        ])

        results[1]["reference_id"] = "run-2:1.0"

        decision = decide_action(
            self.hour,
            results,
            [],
            self.history(results, [])
        )

        self.assertFalse(
            decision["retraining_recommended"]
        )

    def test_persistent_model_drift(self):
        models = [self.model_result]

        decision = decide_action(
            self.hour,
            [],
            models,
            self.history([], models)
        )

        self.assertTrue(
            decision["retraining_recommended"]
        )

        self.assertEqual(
            len(decision["persistent_model_drift"]),
            1
        )

    def test_changed_model_breaks_persistence(self):
        models = [self.model_result]

        previous = self.history(
            [],
            models
        )

        previous[0]["model_results"][0][
            "model_version"
        ] = "old-model"

        decision = decide_action(
            self.hour,
            [],
            models,
            previous
        )

        self.assertFalse(
            decision["retraining_recommended"]
        )

    def execute(self, save):
        with (
            patch(
                "src.agents.drift_agent.load_performance_specs",
                return_value=self.specs
            ),
            patch(
                "src.agents.drift_agent.load_references",
                return_value=self.references
            ),
            patch(
                "src.agents.drift_agent.load_recent_rows",
                return_value=self.rows
            ),
            patch(
                "src.agents.drift_agent.evaluate_performance",
                return_value={
                    "results": [self.model_result],
                    "mature_forecasts": 48
                }
            ),
            patch(
                "src.agents.drift_agent.load_previous_assessments",
                return_value=[]
            )
        ):
            return run_drift(
                self.db,
                self.hour,
                save=save
            )

    def test_dry_run(self):
        document, created = self.execute(
            save=False
        )

        self.assertFalse(created)

        self.assertEqual(
            len(document["data_results"]),
            4
        )

        self.collection.insert_one.assert_not_called()

    def test_assessment_saved(self):
        document, created = self.execute(
            save=True
        )

        self.assertTrue(created)

        self.collection.insert_one.assert_called_once_with(
            document
        )

    def test_existing_assessment_reused(self):
        existing = {
            "_id": self.hour
        }

        self.collection.find_one.return_value = existing

        document, created = run_drift(
            self.db,
            self.hour,
            save=True
        )

        self.assertEqual(document, existing)

        self.assertFalse(created)

        self.collection.insert_one.assert_not_called()

    def test_duplicate_insert_handled(self):
        existing = {
            "_id": self.hour
        }

        self.collection.find_one.side_effect = [
            None,
            existing
        ]

        self.collection.insert_one.side_effect = (
            DuplicateKeyError("Duplicate assessment")
        )

        document, created = self.execute(
            save=True
        )

        self.assertEqual(document, existing)

        self.assertFalse(created)


if __name__ == "__main__":
    unittest.main(verbosity=2)