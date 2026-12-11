import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.agents.drift_snapshot import validate_snapshot, persist_snapshot
from src.database.storage import connect
from src.models.training_data import load_training_data
from src.models.train import TARGETS, RAIN, reg_scores, clf_scores
from src.database.registry import ModelRegistry, STORAGE_BUDGET

from src.models.model_io import (
    pack_model,
    unpack_model,
    predict_artifact
)

from src.database.registry_lock import (
    acquire_registry_lock,
    release_registry_lock
)


MIN_FRESH_ROWS = 168
MIN_RAIN_CLASS_ROWS = 10


def evaluate(artifact, raw, stamps):
    target = artifact["target"]

    actual = raw.loc[stamps, target]

    predicted = predict_artifact(
        artifact,
        raw,
        stamps
    )

    if target == RAIN:
        threshold = artifact["threshold"]

        return clf_scores(
            actual.astype(int),
            (predicted >= threshold).astype(int),
            predicted
        )

    return reg_scores(actual, predicted)


def primary_metric(target):
    return "F1" if target == RAIN else "RMSE"


def better(target, candidate, reference):
    metric = primary_metric(target)

    a = candidate[metric]
    b = reference[metric]

    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Invalid comparison metric")

    if target == RAIN:
        return a > b + 1e-10

    return a < b - 1e-10


def read_timestamps(folder, split_name):
    path = folder / f"{split_name}_timestamps.csv"

    df = pd.read_csv(path)

    stamps = pd.DatetimeIndex(
        pd.to_datetime(df["time"], utc=True)
    )

    if stamps.empty:
        raise ValueError("Empty evaluation timestamps")

    if not stamps.is_unique:
        raise ValueError("Duplicate evaluation timestamps")

    if not stamps.is_monotonic_increasing:
        raise ValueError("Unsorted evaluation timestamps")

    return stamps


def fresh_promotion_timestamps(
    raw, test, previous_data_end, target
):
    cutoff = pd.Timestamp(previous_data_end)

    fresh = test[test > cutoff]

    if len(fresh) < MIN_FRESH_ROWS:
        return None

    actual = raw.loc[fresh, target]

    if actual.isna().any():
        raise ValueError(
            "Missing fresh evaluation targets"
        )

    if target == RAIN:
        positives = int((actual == 1).sum())
        negatives = int((actual == 0).sum())

        if (
            positives < MIN_RAIN_CLASS_ROWS
            or negatives < MIN_RAIN_CLASS_ROWS
        ):
            return None

    return fresh


def prepare_publication(registry, raw, folder, manifest):
    validation = read_timestamps(folder, "validation")
    test = read_timestamps(folder, "test")

    if (
        validation.max() + pd.Timedelta(hours=24)
        >= test.min()
    ):
        raise ValueError(
            "Validation and test periods overlap"
        )

    expected = set(TARGETS) | {RAIN}
    items = manifest["selected_models"]

    if (
        len(items) != len(expected)
        or {item["target"] for item in items} != expected
    ):
        raise ValueError("Incomplete model manifest")

    for name, stamps in (
        ("validation", validation),
        ("test", test)
    ):
        if not stamps.isin(raw.index).all():
            raise ValueError(
                f"Missing {name} timestamps"
            )

    plans = []

    for item in items:
        target = item["target"]
        metric = primary_metric(target)

        print(f"\n===== {target} =====", flush=True)

        payload = (folder / item["artifact"]).read_bytes()

        if len(payload) != item["size_bytes"]:
            raise ValueError("Artifact size mismatch")

        artifact = unpack_model(payload)

        if artifact["target"] != target:
            raise ValueError("Artifact target mismatch")

        if artifact["family"] != item["family"]:
            raise ValueError("Artifact family mismatch")

        if not math.isclose(
            artifact["threshold"],
            item["threshold"]
        ):
            raise ValueError("Artifact threshold mismatch")

        candidate_scores = evaluate(
            artifact, raw, validation
        )

        recorded = item["metrics"]["validation"][metric]

        if not math.isclose(
            candidate_scores[metric],
            recorded,
            rel_tol=1e-5,
            abs_tol=1e-7
        ):
            raise RuntimeError(
                f"Validation score changed for {target}"
            )

        baseline_payload = pack_model(
            target=target,
            family="naive_24h"
        )

        baseline = unpack_model(baseline_payload)

        baseline_scores = evaluate(
            baseline, raw, validation
        )

        print(
            f"Candidate: {artifact['family']} | "
            f"{metric}={candidate_scores[metric]:.4f}"
        )

        print(
            f"Baseline: {metric}="
            f"{baseline_scores[metric]:.4f}"
        )

        if (
            artifact["family"] != "naive_24h"
            and not better(
                target,
                candidate_scores,
                baseline_scores
            )
        ):
            print("Candidate did not beat baseline")

            payload = baseline_payload
            artifact = baseline
            candidate_scores = baseline_scores

        active = registry.get_active(target)
        expected_version = None
        active_scores = None

        fresh = None
        fresh_candidate_scores = None
        fresh_active_scores = None
        fresh_baseline_scores = None

        if active is not None:
            expected_version = active["version"]

            active_payload, active_metadata = registry.load(
                expected_version
            )

            details = active_metadata["details"]

            fresh = fresh_promotion_timestamps(
                raw,
                test,
                details["dataset"]["data_end"],
                target
            )

            if fresh is None:
                print(
                    "Decision: retain active model | "
                    "Insufficient fresh evaluation data"
                )
                continue

            print(
                f"Fresh evaluation rows: {len(fresh)}"
            )

            previous_start = pd.Timestamp(
                details["validation_start"]
            )

            if validation.min() < previous_start:
                raise RuntimeError(
                    "Current evaluation may overlap "
                    "previous model training data"
                )

            active_artifact = unpack_model(
                active_payload
            )

            if active_artifact["target"] != target:
                raise ValueError(
                    "Active model target mismatch"
                )

            active_scores = evaluate(
                active_artifact,
                raw,
                validation
            )

            print(
                f"Active: {active_artifact['family']} | "
                f"{metric}={active_scores[metric]:.4f}"
            )

            if not better(
                target,
                candidate_scores,
                active_scores
            ):
                print("Decision: retain active model")
                continue

            fresh_candidate_scores = evaluate(
                artifact, raw, fresh
            )

            fresh_active_scores = evaluate(
                active_artifact, raw, fresh
            )

            fresh_baseline_scores = evaluate(
                baseline, raw, fresh
            )

            print(
                f"Fresh candidate: {metric}="
                f"{fresh_candidate_scores[metric]:.4f}"
            )

            print(
                f"Fresh active: {metric}="
                f"{fresh_active_scores[metric]:.4f}"
            )

            print(
                f"Fresh baseline: {metric}="
                f"{fresh_baseline_scores[metric]:.4f}"
            )

            if not (
                better(
                    target,
                    fresh_candidate_scores,
                    fresh_active_scores
                )
                and (
                    artifact["family"] == "naive_24h"
                    or better(
                        target,
                        fresh_candidate_scores,
                        fresh_baseline_scores
                    )
                )
            ):
                print(
                    "Decision: retain active model | "
                    "Fresh evaluation requirement not met"
                )
                continue

        test_scores = evaluate(
            artifact,
            raw,
            test
        )

        metadata = {
            "run_id": manifest["run_id"],
            "dataset": manifest["dataset"],
            "dependencies": manifest["dependencies"],
            "features": artifact["features"],
            "reference_features": manifest["features"],
            "threshold": artifact["threshold"],
            "selection_metric": metric,
            "validation": candidate_scores,
            "test": test_scores,
            "baseline_validation": baseline_scores,
            "previous_active_validation": active_scores,
            "validation_start": validation.min().isoformat(),
            "validation_end": validation.max().isoformat(),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "fresh_validation": fresh_candidate_scores,
            "fresh_active_validation": fresh_active_scores,
            "fresh_baseline_validation": fresh_baseline_scores,
            "fresh_validation_rows": (
                len(fresh) if fresh is not None else 0
            ),
            "fresh_validation_start": (
                fresh.min().isoformat()
                if fresh is not None else None
            ),
            "fresh_validation_end": (
                fresh.max().isoformat()
                if fresh is not None else None
            )
        }

        plans.append({
            "target": target,
            "family": artifact["family"],
            "payload": payload,
            "metadata": metadata,
            "expected_version": expected_version
        })

        print("Decision: publish candidate")

    return plans


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("folder")

    parser.add_argument(
        "--apply",
        action="store_true"
    )

    args = parser.parse_args()

    folder = Path(args.folder)

    manifest = json.loads(
        (folder / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    client, db = connect()
    lock_owner = None

    try:
        if args.apply:
            lock_owner = acquire_registry_lock(db)

        registry = ModelRegistry(db)

        print("Loading evaluation data", flush=True)

        raw, features, targets = load_training_data(db)

        cutoff = pd.Timestamp(
            manifest["dataset"]["data_end"]
        )

        raw = raw.loc[:cutoff]

        plans = prepare_publication(
            registry,
            raw,
            folder,
            manifest
        )

        used = registry.storage_usage()

        additional = sum(
            len(plan["payload"])
            for plan in plans
        )

        projected = used + additional

        print("\n===== PUBLICATION SUMMARY =====")
        print("Candidates to publish:", len(plans))
        print(f"Current usage: {used / 1e6:.2f} MB")
        print(f"Additional artifacts: {additional / 1e6:.2f} MB")
        print(f"Projected usage: {projected / 1e6:.2f} MB")

        if projected + 5_000_000 > STORAGE_BUDGET:
            raise RuntimeError(
                "Publication exceeds storage budget"
            )

        reference = None

        if plans or "drift_reference" in manifest:
            reference = validate_snapshot(
                manifest,
                read_timestamps(folder, "validation"),
                read_timestamps(folder, "test")
            )
            print("Training reference validated:", reference["_id"])

        if not args.apply:
            print("\nDry run completed successfully")
            print("No model artifacts were published")
            return

        if plans:
            persist_snapshot(db, reference)

        for plan in plans:
            version = registry.register(
                target=plan["target"],
                family=plan["family"],
                payload=plan["payload"],
                metadata=plan["metadata"]
            )

            registry.promote(
                plan["target"],
                version,
                plan["expected_version"]
            )

        print("\n===== ACTIVE MODELS =====")

        active = registry.list_active()

        for record in active:
            print(
                f"{record['_id']:34s} "
                f"{record['family']:20s} "
                f"{record['version']}"
            )

        print("\nTotal active models:", len(active))

        print(
            "Database usage:",
            round(registry.storage_usage() / 1e6, 2),
            "MB"
        )

        print("Model publication completed successfully")

    finally:
        try:
            if lock_owner is not None:
                release_registry_lock(db, lock_owner)

        finally:
            client.close()


if __name__ == "__main__":
    main()