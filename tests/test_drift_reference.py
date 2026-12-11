import copy
import unittest

import numpy as np
import pandas as pd

from unittest.mock import MagicMock, patch

from src.models.train import RAIN, split

from src.agents.drift_reference import (
    reference_id,
    reconstruct_training_frames,
    build_reference,
    validate_reference,
    prepare_references
)


class DriftReferenceTests(unittest.TestCase):

    def setUp(self):
        index = pd.date_range(
            "2025-01-01",
            periods=2424,
            freq="h",
            tz="UTC"
        )

        self.features = [
            "us_aqi",
            "temperature_2m"
        ]

        self.targets = [RAIN]

        self.raw = pd.DataFrame(
            {
                "us_aqi": np.arange(2424) % 200,
                "temperature_2m": (
                    20 + np.arange(2424) % 15
                ),
                RAIN: np.arange(2424) % 2,
                "was_imputed": 0
            },
            index=index
        )

        historical = self.raw.iloc[:2400]

        ready = historical.iloc[:-24]

        train, validation, test = split(ready)

        self.spec = {
            "run_id": "test-training-run",
            "features": self.features,
            "dataset": {
                "total_rows": len(historical),
                "complete_rows": len(ready),
                "feature_count": len(self.features),
                "target_count": len(self.targets),
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(test),
                "excluded_boundary_rows": (
                    len(ready)
                    - len(train)
                    - len(validation)
                    - len(test)
                ),
                "data_start": (
                    historical.index.min().isoformat()
                ),
                "data_end": (
                    historical.index.max().isoformat()
                ),
                "latest_complete": (
                    ready.index.max().isoformat()
                ),
                "rain_share_train": float(
                    train[RAIN].mean()
                ),
                "rain_share_validation": float(
                    validation[RAIN].mean()
                ),
                "rain_share_test": float(
                    test[RAIN].mean()
                )
            },
            "validation_start": (
                validation.index.min().isoformat()
            ),
            "validation_end": (
                validation.index.max().isoformat()
            ),
            "validation_rows": len(validation),
            "test_rows": len(test)
        }

        self.manifest = {
            "run_id": self.spec["run_id"],
            "dataset": self.spec["dataset"],
            "evaluation_rows": {
                "train": len(train) - 23,
                "validation": len(validation),
                "test": len(test)
            }
        }

        self.collection = MagicMock()

        self.collection.find_one.return_value = None

        self.db = {
            "drift_references": self.collection
        }

    def build(self):
        return build_reference(
            self.raw,
            self.features,
            self.targets,
            self.spec,
            self.manifest
        )

    def test_reference_reconstruction(self):
        frames = reconstruct_training_frames(
            self.raw,
            self.features,
            self.targets,
            self.spec
        )

        self.assertEqual(
            {
                name: len(part)
                for name, part in frames.items()
            },
            self.manifest["evaluation_rows"]
        )

    def test_future_rows_excluded(self):
        original = self.build()

        self.raw.iloc[2400:, 0] = 999999

        updated = self.build()

        self.assertEqual(
            original["distributions"],
            updated["distributions"]
        )

    def test_reference_distributions(self):
        document = self.build()

        self.assertEqual(
            document["_id"],
            reference_id(self.spec["run_id"])
        )

        self.assertEqual(
            document["feature_count"],
            2
        )

        self.assertEqual(
            set(document["distributions"]),
            set(self.features)
        )

        for distribution in document["distributions"].values():
            self.assertEqual(
                distribution["sample_count"],
                document["reference_rows"]
            )

            self.assertEqual(
                sum(distribution["counts"]),
                document["reference_rows"]
            )

        validate_reference(
            document,
            self.spec,
            self.manifest
        )

    def test_missing_historical_rows(self):
        self.raw = self.raw.drop(
            self.raw.index[100]
        )

        with self.assertRaises(ValueError):
            self.build()

    def test_feature_schema_mismatch(self):
        with self.assertRaises(ValueError):
            build_reference(
                self.raw,
                ["unknown_feature"],
                self.targets,
                self.spec
            )

    def test_manifest_mismatch(self):
        manifest = copy.deepcopy(self.manifest)

        manifest["evaluation_rows"]["train"] += 1

        with self.assertRaises(ValueError):
            build_reference(
                self.raw,
                self.features,
                self.targets,
                self.spec,
                manifest
            )

    def test_corrupted_reference(self):
        document = self.build()

        document["distributions"]["us_aqi"][
            "counts"
        ][0] += 1

        with self.assertRaises(ValueError):
            validate_reference(
                document,
                self.spec,
                self.manifest
            )

    @patch(
        "src.agents.drift_reference.load_training_data"
    )
    @patch(
        "src.agents.drift_reference.active_reference_specs"
    )
    def test_dry_run(self, specs, load):
        specs.return_value = {
            self.spec["run_id"]: self.spec
        }

        load.return_value = (
            self.raw,
            self.features,
            self.targets
        )

        references = prepare_references(
            self.db,
            save=False,
            manifest=self.manifest
        )

        self.assertEqual(len(references), 1)

        self.collection.insert_one.assert_not_called()

    @patch(
        "src.agents.drift_reference.load_training_data"
    )
    @patch(
        "src.agents.drift_reference.active_reference_specs"
    )
    def test_reference_persistence(self, specs, load):
        specs.return_value = {
            self.spec["run_id"]: self.spec
        }

        load.return_value = (
            self.raw,
            self.features,
            self.targets
        )

        references = prepare_references(
            self.db,
            save=True,
            manifest=self.manifest
        )

        self.collection.insert_one.assert_called_once_with(
            references[self.spec["run_id"]]
        )

    @patch(
        "src.agents.drift_reference.load_training_data"
    )
    @patch(
        "src.agents.drift_reference.active_reference_specs"
    )
    def test_existing_reference_reused(self, specs, load):
        specs.return_value = {
            self.spec["run_id"]: self.spec
        }

        existing = self.build()

        self.collection.find_one.return_value = existing

        references = prepare_references(
            self.db,
            save=True,
            manifest=self.manifest
        )

        self.assertEqual(
            references[self.spec["run_id"]],
            existing
        )

        load.assert_not_called()

        self.collection.insert_one.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)