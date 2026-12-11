import copy
import json
import unittest

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from pymongo.errors import DuplicateKeyError

from src.agents.drift_reference import active_reference_specs
from src.models.train import TARGETS, RAIN

from src.agents.drift_snapshot import (
    SOURCE,
    capture_snapshot,
    validate_snapshot,
    persist_snapshot
)


class DriftSnapshotTests(unittest.TestCase):

    def setUp(self):
        index = pd.date_range(
            "2025-01-01", periods=500, freq="h", tz="UTC"
        )

        raw = pd.DataFrame({
            "us_aqi": np.arange(500, dtype=float),
            "temperature_2m": np.full(500, 25.0)
        }, index=index)

        self.frames = {
            "train": raw.iloc[23:200].copy(),
            "validation": raw.iloc[224:324].copy(),
            "test": raw.iloc[348:448].copy()
        }

        self.manifest = {
            "run_id": "snapshot-test",
            "dataset": {
                "data_start": index.min().isoformat(),
                "data_end": index.max().isoformat(),
                "feature_count": 2,
                "train_rows": 200
            },
            "features": list(raw.columns),
            "evaluation_rows": {
                name: len(part)
                for name, part in self.frames.items()
            }
        }

        self.manifest["drift_reference"] = capture_snapshot(
            self.manifest["run_id"],
            self.manifest["dataset"],
            self.manifest["features"],
            self.frames
        )

        self.collection = MagicMock()
        self.db = {"drift_references": self.collection}

    def validate(self, manifest=None):
        return validate_snapshot(
            self.manifest if manifest is None else manifest,
            self.frames["validation"].index,
            self.frames["test"].index
        )

    def test_json_round_trip(self):
        manifest = json.loads(json.dumps(self.manifest, allow_nan=False))
        document = self.validate(manifest)
        self.assertEqual(document["source"], SOURCE)
        self.assertEqual(document["reference_rows"], 177)
        self.assertIsNotNone(document["created_at"].utcoffset())
        self.collection.insert_one.assert_not_called()

    def test_training_only_distributions(self):
        before = copy.deepcopy(self.manifest["drift_reference"]["distributions"])
        self.frames["validation"].loc[:, "us_aqi"] = 9999.0
        self.frames["test"].loc[:, "us_aqi"] = 9999.0
        after = capture_snapshot(
            self.manifest["run_id"], self.manifest["dataset"],
            self.manifest["features"], self.frames
        )
        self.assertEqual(before, after["distributions"])

    def test_missing_snapshot_rejected(self):
        self.manifest.pop("drift_reference")
        with self.assertRaises(ValueError):
            self.validate()

    def test_manifest_mismatch_rejected(self):
        self.manifest["evaluation_rows"]["train"] += 1
        with self.assertRaises(ValueError):
            self.validate()

    def test_boundary_overlap_rejected(self):
        self.manifest["drift_reference"]["training_end"] = (
            self.frames["validation"].index.min().isoformat()
        )
        with self.assertRaises(ValueError):
            self.validate()

    def test_corrupt_histogram_rejected(self):
        distribution = self.manifest["drift_reference"]["distributions"]["us_aqi"]
        distribution["edges"][1] = distribution["edges"][0]
        with self.assertRaises(ValueError):
            self.validate()

    def test_baseline_uses_monitoring_schema(self):
        features = [f"feature_{i}" for i in range(78)]
        targets = list(TARGETS) + [RAIN]
        active = MagicMock()
        artifacts = MagicMock()
        active.find.return_value = [
            {"_id": target, "version": target, "family": "naive_24h"}
            for target in targets
        ]
        details = {
            "run_id": "baseline-run",
            "dataset": {},
            "features": [],
            "reference_features": features,
            "validation_start": "start",
            "validation_end": "end",
            "validation_rows": 100,
            "test_rows": 100
        }
        artifacts.find_one.side_effect = lambda query: {
            "metadata": {"target": query["_id"], "details": details}
        }
        specs = active_reference_specs({
            "active_models": active,
            "model_artifacts.files": artifacts
        })
        self.assertEqual(specs["baseline-run"]["features"], features)

    def test_persistence(self):
        document = self.validate()
        self.assertTrue(persist_snapshot(self.db, document))
        self.collection.insert_one.assert_called_once_with(document)

    def test_existing_reference_reused(self):
        document = self.validate()
        self.collection.insert_one.side_effect = DuplicateKeyError("duplicate")
        self.collection.find_one.return_value = copy.deepcopy(document)
        self.assertFalse(persist_snapshot(self.db, document))

    def test_conflicting_reference_rejected(self):
        document = self.validate()
        existing = copy.deepcopy(document)
        existing["source"] = "different"
        self.collection.insert_one.side_effect = DuplicateKeyError("duplicate")
        self.collection.find_one.return_value = existing
        with self.assertRaises(ValueError):
            persist_snapshot(self.db, document)


if __name__ == "__main__":
    unittest.main(verbosity=2)
