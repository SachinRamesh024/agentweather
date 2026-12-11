import argparse

from collections import Counter
from datetime import datetime, timedelta, timezone
from time import perf_counter

from pymongo.errors import DuplicateKeyError

from src.database.storage import connect

from src.agents.drift_metrics import (
    DRIFT_VERSION,
    assess_data_drift
)

from src.agents.drift_reference import (
    REFERENCE_COLLECTION,
    active_reference_specs,
    reference_id,
    validate_reference
)

from src.agents.drift_performance import (
    completed_hour,
    evaluation_bounds,
    load_performance_specs,
    evaluate_performance,
    read_actual
)


PERSISTENCE_HOURS = 3
MIN_SIGNIFICANT_FEATURES = 2

PRIMARY_FEATURES = {
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
    "us_aqi",
    "pm10",
    "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "uv_index",
    "wind_dir_sin",
    "wind_dir_cos"
}


def utc_now():
    return datetime.now(timezone.utc)


def load_references(db, performance_specs):
    specs = active_reference_specs(db)

    expected_runs = {
        spec["run_id"]
        for spec in performance_specs.values()
    }

    if set(specs) != expected_runs:
        raise RuntimeError(
            "Active model registry changed during assessment"
        )

    references = {}

    for run_id, spec in specs.items():
        identifier = reference_id(run_id)

        document = db[REFERENCE_COLLECTION].find_one({
            "_id": identifier
        })

        if document is None:
            raise RuntimeError(
                f"Missing drift reference: {identifier}"
            )

        validate_reference(document, spec)

        references[run_id] = document

    return references


def load_recent_rows(db, as_of, references):
    start, end = evaluation_bounds(as_of)

    features = sorted({
        feature
        for reference in references.values()
        for feature in reference["features"]
    })

    projection = {
        "_id": 0,
        "time": 1,
        "was_imputed": 1,
        **{
            feature: 1
            for feature in features
        }
    }

    rows = list(
        db["features"].find(
            {
                "time": {
                    "$gte": start,
                    "$lte": end
                }
            },
            projection
        ).sort("time", 1)
    )

    seen = set()

    for row in rows:
        timestamp = row["time"]

        if timestamp in seen:
            raise ValueError(
                "Duplicate recent feature timestamp"
            )

        if not start <= timestamp <= end:
            raise ValueError(
                "Feature outside assessment window"
            )

        if (
            timestamp.minute != 0
            or timestamp.second != 0
            or timestamp.microsecond != 0
        ):
            raise ValueError(
                "Non-hourly feature timestamp"
            )

        seen.add(timestamp)

    return rows


def assess_recent_data(references, rows):
    results = []

    for run_id, reference in references.items():
        for feature in reference["features"]:
            values = []

            for row in rows:
                value = read_actual(row, feature)

                if value is not None:
                    values.append(value)

            result = assess_data_drift(
                feature,
                reference["distributions"][feature],
                values
            )

            result.update({
                "run_id": run_id,
                "reference_id": reference["_id"],
                "primary_feature": (
                    feature in PRIMARY_FEATURES
                ),
                "trigger_eligible": (
                    result["trigger_eligible"]
                    and feature in PRIMARY_FEATURES
                ),
                "missing_values": (
                    len(rows) - len(values)
                )
            })

            results.append(result)

    return results


def significant_keys(data_results, model_results):
    keys = set()

    for result in data_results:
        if (
            result["drift_detected"]
            and result["trigger_eligible"]
        ):
            keys.add((
                "data",
                result["reference_id"],
                result["metric"]
            ))

    for result in model_results:
        if (
            result["drift_detected"]
            and result["trigger_eligible"]
        ):
            keys.add((
                "model",
                result["model_version"],
                result["metric"]
            ))

    return keys


def load_previous_assessments(db, as_of):
    previous = []

    for offset in range(1, PERSISTENCE_HOURS):
        timestamp = as_of - timedelta(hours=offset)

        document = db["drift_logs"].find_one({
            "_id": timestamp
        })

        if (
            document is not None
            and document["drift_version"] == DRIFT_VERSION
        ):
            previous.append(document)

    return previous


def decide_action(
    as_of,
    data_results,
    model_results,
    previous
):
    current = significant_keys(
        data_results,
        model_results
    )

    persistent = current.copy()

    history = {
        document["_id"]: document
        for document in previous
    }

    available_hours = 1

    for offset in range(1, PERSISTENCE_HOURS):
        timestamp = as_of - timedelta(hours=offset)

        document = history.get(timestamp)

        if document is None:
            persistent.clear()
            break

        available_hours += 1

        persistent &= significant_keys(
            document["data_results"],
            document["model_results"]
        )

    data_groups = {}

    persistent_models = []

    for drift_type, identifier, metric in sorted(
        persistent
    ):
        if drift_type == "data":
            data_groups.setdefault(
                identifier,
                []
            ).append(metric)

        else:
            persistent_models.append({
                "model_version": identifier,
                "metric": metric
            })

    qualifying_data = [
        {
            "reference_id": identifier,
            "features": features
        }
        for identifier, features in data_groups.items()
        if len(features) >= MIN_SIGNIFICANT_FEATURES
    ]

    recommended = bool(
        qualifying_data or persistent_models
    )

    if recommended:
        action = "recommend_retraining"

    elif current:
        action = "monitor_persistence"

    else:
        action = "monitor"

    return {
        "action": action,
        "retraining_recommended": recommended,
        "persistence_hours": PERSISTENCE_HOURS,
        "available_assessment_hours": available_hours,
        "current_eligible_significant": len(current),
        "persistent_significant": len(persistent),
        "persistent_data_drift": qualifying_data,
        "persistent_model_drift": persistent_models
    }


def status_counts(results):
    return dict(
        Counter(
            result["status"]
            for result in results
        )
    )


def run_drift(db, as_of, save=True):
    started = perf_counter()

    start, as_of = evaluation_bounds(as_of)

    collection = db["drift_logs"]

    if save:
        existing = collection.find_one({
            "_id": as_of
        })

        if existing is not None:
            print("Drift assessment already exists")

            return existing, False

    performance_specs = load_performance_specs(db)

    references = load_references(
        db,
        performance_specs
    )

    rows = load_recent_rows(
        db,
        as_of,
        references
    )

    data_results = assess_recent_data(
        references,
        rows
    )

    performance = evaluate_performance(
        db,
        as_of,
        specs=performance_specs
    )

    model_results = performance["results"]

    previous = load_previous_assessments(
        db,
        as_of
    )

    decision = decide_action(
        as_of,
        data_results,
        model_results,
        previous
    )

    if load_performance_specs(db) != performance_specs:
        raise RuntimeError(
            "Active models changed during assessment"
        )

    document = {
        "_id": as_of,
        "observation_time": as_of,
        "created_at": utc_now(),
        "drift_version": DRIFT_VERSION,
        "window_start": start,
        "window_end": as_of,
        "recent_feature_rows": len(rows),
        "imputed_feature_rows": sum(
            row.get("was_imputed") is True
            for row in rows
        ),
        "reference_ids": sorted(
            reference["_id"]
            for reference in references.values()
        ),
        "model_versions": {
            target: spec["version"]
            for target, spec in performance_specs.items()
        },
        "data_status_counts": status_counts(
            data_results
        ),
        "model_status_counts": status_counts(
            model_results
        ),
        "mature_forecasts": (
            performance["mature_forecasts"]
        ),
        "data_results": data_results,
        "model_results": model_results,
        "decision": decision,
        "duration_seconds": round(
            perf_counter() - started,
            3
        )
    }

    if not save:
        return document, False

    try:
        collection.insert_one(document)

        return document, True

    except DuplicateKeyError:
        existing = collection.find_one({
            "_id": as_of
        })

        if existing is None:
            raise

        return existing, False


def print_assessment(document):
    print("\n===== DRIFT ASSESSMENT =====")

    print(
        "Observation time:",
        document["observation_time"]
    )

    print(
        "Window start:",
        document["window_start"]
    )

    print(
        "Window end:",
        document["window_end"]
    )

    print(
        "Recent feature rows:",
        document["recent_feature_rows"]
    )

    print(
        "Imputed feature rows:",
        document["imputed_feature_rows"]
    )

    print(
        "Training references:",
        len(document["reference_ids"])
    )

    print(
        "Data drift assessments:",
        len(document["data_results"])
    )

    print(
        "Data drift status:",
        document["data_status_counts"]
    )

    print(
        "Model drift assessments:",
        len(document["model_results"])
    )

    print(
        "Model drift status:",
        document["model_status_counts"]
    )

    print(
        "Mature forecasts:",
        document["mature_forecasts"]
    )

    print("\n===== TOP DATA DRIFT SCORES =====")

    scored = [
        result
        for result in document["data_results"]
        if result["score"] is not None
    ]

    scored.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    for result in scored[:10]:
        print(
            f"{result['metric']} | "
            f"PSI: {result['score']:.4f} | "
            f"{result['status']} | "
            f"Trigger eligible: "
            f"{result['trigger_eligible']}"
        )

    print("\n===== MODEL DRIFT =====")

    for result in document["model_results"]:
        print(
            f"{result['metric']} | "
            f"{result['method']}: "
            f"{result['score']} | "
            f"Samples: {result['sample_count']} | "
            f"{result['status']}"
        )

    print("\n===== RETRAINING DECISION =====")

    decision = document["decision"]

    for key, value in decision.items():
        print(f"{key}: {value}")

    print(
        "\nDuration:",
        document["duration_seconds"],
        "seconds"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    args = parser.parse_args()

    client, db = connect()

    try:
        document, created = run_drift(
            db,
            completed_hour(),
            save=not args.dry_run
        )

        print_assessment(document)

        if args.dry_run:
            print("\nDry run completed")
            print("No drift assessments written")

        elif created:
            print("\nDrift assessment saved")

        else:
            print("\nExisting assessment retained")

        print("No retraining workflow dispatched")

    finally:
        client.close()


if __name__ == "__main__":
    main()