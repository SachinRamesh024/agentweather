from datetime import datetime, timezone

import numpy as np
import pandas as pd

from pymongo.errors import DuplicateKeyError

from src.agents.drift_metrics import DRIFT_VERSION, build_psi_reference
from src.agents.drift_reference import (
    REFERENCE_COLLECTION,
    reference_id,
    validate_reference
)


SOURCE = "training_snapshot_eligible_endpoints"


def capture_snapshot(run_id, dataset, features, frames):
    train = frames["train"]
    validation = frames["validation"]
    features = list(features)

    document = {
        "_id": reference_id(run_id),
        "run_id": run_id,
        "drift_version": DRIFT_VERSION,
        "source": SOURCE,
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ),
        "dataset": dataset,
        "features": features,
        "feature_count": len(features),
        "reference_rows": len(train),
        "training_start": train.index.min().isoformat(),
        "training_end": train.index.max().isoformat(),
        "validation_start": validation.index.min().isoformat(),
        "validation_end": validation.index.max().isoformat(),
        "evaluation_rows": {
            name: len(frames[name])
            for name in ("train", "validation", "test")
        },
        "distributions": {
            feature: build_psi_reference(
                train[feature].to_numpy(dtype=float)
            )
            for feature in features
        }
    }

    return document


def validate_snapshot(manifest, validation, test):
    document = manifest.get("drift_reference")

    if document is None:
        raise ValueError("Training manifest has no captured drift reference")

    if document["source"] != SOURCE:
        raise ValueError("Invalid snapshot source")

    spec = {
        "run_id": manifest["run_id"],
        "dataset": manifest["dataset"],
        "features": manifest["features"],
        "validation_start": validation.min().isoformat(),
        "validation_end": validation.max().isoformat(),
        "validation_rows": len(validation),
        "test_rows": len(test)
    }

    validate_reference(document, spec, manifest)

    if len(set(spec["features"])) != len(spec["features"]):
        raise ValueError("Duplicate monitoring features")

    if len(spec["features"]) != spec["dataset"]["feature_count"]:
        raise ValueError("Monitoring schema size mismatch")

    if document["reference_rows"] > spec["dataset"]["train_rows"]:
        raise ValueError("Reference exceeds original training population")

    start = pd.Timestamp(document["training_start"])
    end = pd.Timestamp(document["training_end"])
    data_start = pd.Timestamp(spec["dataset"]["data_start"])
    data_end = pd.Timestamp(spec["dataset"]["data_end"])
    horizon = pd.Timedelta(hours=24)

    if not data_start <= start <= end < data_end:
        raise ValueError("Invalid reference training boundaries")

    if end + horizon >= validation.min():
        raise ValueError("Reference overlaps validation period")

    if validation.max() + horizon >= test.min():
        raise ValueError("Validation overlaps test period")

    if test.max() + horizon > data_end:
        raise ValueError("Test targets exceed training data cutoff")

    for distribution in document["distributions"].values():
        edges = np.asarray(distribution["edges"], dtype=float)
        counts = np.asarray(distribution["counts"], dtype=float)

        if (
            edges.ndim != 1
            or counts.ndim != 1
            or not np.isfinite(edges).all()
            or not np.isfinite(counts).all()
            or not (np.diff(edges) > 0).all()
            or (counts < 0).any()
            or not (counts == np.floor(counts)).all()
        ):
            raise ValueError("Invalid reference histogram")

    created_at = datetime.fromisoformat(document["created_at"])

    if created_at.utcoffset() is None:
        raise ValueError("Reference creation time must be timezone-aware")

    return {**document, "created_at": created_at.astimezone(timezone.utc)}


def persist_snapshot(db, document):
    collection = db[REFERENCE_COLLECTION]

    try:
        collection.insert_one(document)
        print("Training reference saved:", document["_id"])
        return True

    except DuplicateKeyError:
        existing = collection.find_one({"_id": document["_id"]})

        if existing is None:
            raise

        if existing != document:
            raise ValueError("Conflicting training reference already exists")

        print("Existing training reference retained:", document["_id"])
        return False
