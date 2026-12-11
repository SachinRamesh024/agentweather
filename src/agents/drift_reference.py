import argparse
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pymongo.errors import DuplicateKeyError

from src.agents.drift_metrics import (
    DRIFT_VERSION,
    build_psi_reference
)

from src.database.storage import connect

from src.models.train import TARGETS, RAIN, split
from src.models.training_data import load_training_data


REFERENCE_COLLECTION = "drift_references"

HORIZON = pd.Timedelta(hours=24)


def reference_id(run_id):
    return f"{run_id}:{DRIFT_VERSION}"


def active_reference_specs(db):
    active = list(db["active_models"].find({}))

    expected = set(TARGETS) | {RAIN}

    if (
        len(active) != len(expected)
        or {record["_id"] for record in active} != expected
    ):
        raise ValueError("Incomplete active model registry")

    specs = {}

    for record in active:
        target = record["_id"]

        artifact = db["model_artifacts.files"].find_one({
            "_id": record["version"]
        })

        if artifact is None:
            raise RuntimeError(
                f"Missing model artifact: {target}"
            )

        metadata = artifact["metadata"]

        if metadata["target"] != target:
            raise ValueError("Model target mismatch")

        details = metadata["details"]

        spec = {
            "run_id": details["run_id"],
            "dataset": details["dataset"],
            "features": details.get(
                "reference_features", details["features"]
            ),
            "validation_start": details["validation_start"],
            "validation_end": details["validation_end"],
            "validation_rows": details["validation_rows"],
            "test_rows": details["test_rows"]
        }

        if (
            len(spec["features"]) != 78
            or len(set(spec["features"])) != 78
        ):
            raise ValueError("Invalid reference feature schema")

        run_id = spec["run_id"]

        if run_id in specs:
            if specs[run_id] != spec:
                raise ValueError(
                    f"Inconsistent metadata for run {run_id}"
                )

        else:
            specs[run_id] = spec

    return specs


def reconstruct_training_frames(
    raw,
    available_features,
    targets,
    spec
):
    from src.pipelines.training_pipeline import eligible_rows

    dataset = spec["dataset"]
    features = spec["features"]

    if set(features) != set(available_features):
        raise ValueError("Historical feature schema mismatch")

    start = pd.Timestamp(dataset["data_start"])
    end = pd.Timestamp(dataset["data_end"])

    historical = raw.loc[
        (raw.index >= start)
        & (raw.index <= end)
    ].copy()

    if historical.empty:
        raise ValueError("Historical dataset is empty")

    if not historical.index.is_unique:
        raise ValueError("Duplicate historical timestamps")

    if not historical.index.is_monotonic_increasing:
        raise ValueError("Historical timestamps are not sorted")

    if (
        historical.index.min() != start
        or historical.index.max() != end
    ):
        raise ValueError("Historical dataset boundary mismatch")

    if len(historical) != dataset["total_rows"]:
        raise ValueError(
            "Historical row count differs from original training"
        )

    ready = historical.loc[
        historical.index + HORIZON <= end
    ].dropna(
        subset=features + targets + ["was_imputed"]
    ).copy()

    if len(ready) != dataset["complete_rows"]:
        raise ValueError(
            "Complete row count differs from original training"
        )

    if ready.empty:
        raise ValueError("No complete historical samples")

    if ready.index.max() != pd.Timestamp(
        dataset["latest_complete"]
    ):
        raise ValueError("Latest complete timestamp mismatch")

    if not ready[RAIN].isin([0, 1]).all():
        raise ValueError("Invalid historical rain labels")

    train, validation, test = split(ready)

    original_frames = {
        "train": train,
        "validation": validation,
        "test": test
    }

    for name, part in original_frames.items():
        if part.empty:
            raise ValueError(f"Empty historical {name} split")

        if len(part) != dataset[f"{name}_rows"]:
            raise ValueError(
                f"Historical {name} row count mismatch"
            )

        if not math.isclose(
            float(part[RAIN].mean()),
            dataset[f"rain_share_{name}"],
            rel_tol=1e-9,
            abs_tol=1e-12
        ):
            raise ValueError(
                f"Historical {name} rain share mismatch"
            )

    excluded = len(ready) - sum(
        len(part) for part in original_frames.values()
    )

    if excluded != dataset["excluded_boundary_rows"]:
        raise ValueError("Boundary exclusion mismatch")

    if train.index.max() + HORIZON >= validation.index.min():
        raise ValueError("Training boundary leakage")

    if validation.index.max() + HORIZON >= test.index.min():
        raise ValueError("Validation boundary leakage")

    frames = {
        name: eligible_rows(
            historical,
            part,
            features
        )
        for name, part in original_frames.items()
    }

    if len(frames["validation"]) != spec["validation_rows"]:
        raise ValueError("Eligible validation row count mismatch")

    if len(frames["test"]) != spec["test_rows"]:
        raise ValueError("Eligible test row count mismatch")

    if frames["validation"].index.min() != pd.Timestamp(
        spec["validation_start"]
    ):
        raise ValueError("Validation start mismatch")

    if frames["validation"].index.max() != pd.Timestamp(
        spec["validation_end"]
    ):
        raise ValueError("Validation end mismatch")

    return frames


def verify_manifest(document, manifest):
    if manifest is None:
        return

    if manifest.get("run_id") is not None:
        if manifest["run_id"] != document["run_id"]:
            raise ValueError("Manifest training run mismatch")

    if manifest["dataset"] != document["dataset"]:
        raise ValueError("Manifest dataset mismatch")

    if manifest["evaluation_rows"] != document["evaluation_rows"]:
        raise ValueError("Manifest eligible row count mismatch")


def build_reference(
    raw,
    available_features,
    targets,
    spec,
    manifest=None
):
    frames = reconstruct_training_frames(
        raw,
        available_features,
        targets,
        spec
    )

    train = frames["train"]
    features = spec["features"]

    distributions = {
        feature: build_psi_reference(
            train[feature].to_numpy(dtype=float)
        )
        for feature in features
    }

    document = {
        "_id": reference_id(spec["run_id"]),
        "run_id": spec["run_id"],
        "drift_version": DRIFT_VERSION,
        "source": "reconstructed_historical_features",
        "created_at": datetime.now(timezone.utc),
        "dataset": spec["dataset"],
        "features": features,
        "feature_count": len(features),
        "reference_rows": len(train),
        "training_start": train.index.min().isoformat(),
        "training_end": train.index.max().isoformat(),
        "validation_start": spec["validation_start"],
        "validation_end": spec["validation_end"],
        "evaluation_rows": {
            name: len(part)
            for name, part in frames.items()
        },
        "distributions": distributions
    }

    verify_manifest(document, manifest)

    return document


def validate_reference(document, spec, manifest=None):
    if document["_id"] != reference_id(spec["run_id"]):
        raise ValueError("Reference ID mismatch")

    if document["run_id"] != spec["run_id"]:
        raise ValueError("Reference run mismatch")

    if document["drift_version"] != DRIFT_VERSION:
        raise ValueError("Reference version mismatch")

    if document["dataset"] != spec["dataset"]:
        raise ValueError("Reference dataset mismatch")

    if document["features"] != spec["features"]:
        raise ValueError("Reference feature mismatch")

    if document["feature_count"] != len(spec["features"]):
        raise ValueError("Reference feature count mismatch")

    if set(document["distributions"]) != set(spec["features"]):
        raise ValueError("Incomplete reference distributions")

    rows = document["reference_rows"]

    if rows < 2:
        raise ValueError("Insufficient reference rows")

    if document["evaluation_rows"]["train"] != rows:
        raise ValueError("Reference training row count mismatch")

    if (
        document["evaluation_rows"]["validation"]
        != spec["validation_rows"]
    ):
        raise ValueError("Reference validation row count mismatch")

    if document["evaluation_rows"]["test"] != spec["test_rows"]:
        raise ValueError("Reference test row count mismatch")

    for field in ["validation_start", "validation_end"]:
        if document[field] != spec[field]:
            raise ValueError(f"Reference {field} mismatch")

    for distribution in document["distributions"].values():
        if distribution["sample_count"] != rows:
            raise ValueError("Distribution sample count mismatch")

        if sum(distribution["counts"]) != rows:
            raise ValueError("Distribution bin count mismatch")

        if len(distribution["counts"]) != len(distribution["edges"]) + 1:
            raise ValueError("Invalid distribution structure")

    verify_manifest(document, manifest)


def prepare_references(db, save=False, manifest=None):
    specs = active_reference_specs(db)

    collection = db[REFERENCE_COLLECTION]

    references = {}
    historical_data = None

    for run_id, spec in specs.items():
        identifier = reference_id(run_id)

        existing = collection.find_one({
            "_id": identifier
        })

        if existing is not None:
            validate_reference(
                existing,
                spec,
                manifest
            )

            references[run_id] = existing

            print(
                f"Existing reference retained: {identifier}"
            )

            continue

        if historical_data is None:
            historical_data = load_training_data(db)

        raw, features, targets = historical_data

        document = build_reference(
            raw,
            features,
            targets,
            spec,
            manifest
        )

        validate_reference(
            document,
            spec,
            manifest
        )

        if save:
            try:
                collection.insert_one(document)

                print(
                    f"Reference saved: {identifier}"
                )

            except DuplicateKeyError:
                document = collection.find_one({
                    "_id": identifier
                })

                if document is None:
                    raise

                validate_reference(
                    document,
                    spec,
                    manifest
                )

                print(
                    f"Concurrent reference retained: {identifier}"
                )

        else:
            print(
                f"Reference prepared: {identifier}"
            )

        references[run_id] = document

    return references


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true"
    )

    parser.add_argument(
        "--manifest",
        type=Path
    )

    args = parser.parse_args()

    manifest = None

    if args.manifest is not None:
        with args.manifest.open(
            encoding="utf-8"
        ) as file:
            manifest = json.load(file)

    client, db = connect()

    try:
        references = prepare_references(
            db,
            save=args.apply,
            manifest=manifest
        )

        print("\n===== DRIFT REFERENCES =====")

        for run_id, document in references.items():
            print("\nTraining run:", run_id)

            print(
                "Reference ID:",
                document["_id"]
            )

            print(
                "Source:",
                document["source"]
            )

            print(
                "Original dataset cutoff:",
                document["dataset"]["data_end"]
            )

            print(
                "Training reference rows:",
                document["reference_rows"]
            )

            print(
                "Training start:",
                document["training_start"]
            )

            print(
                "Training end:",
                document["training_end"]
            )

            print(
                "Feature distributions:",
                document["feature_count"]
            )

            print(
                "Eligible rows:",
                document["evaluation_rows"]
            )

            print(
                "AQI reference:",
                document["distributions"]["us_aqi"]
            )

        print(
            "\nTotal references:",
            len(references)
        )

        if args.apply:
            print("Reference persistence completed")

        else:
            print("Dry run completed")
            print("No reference documents written")

    finally:
        client.close()


if __name__ == "__main__":
    main()