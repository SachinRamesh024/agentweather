import math

from datetime import datetime, timedelta, timezone

from src.database.storage import connect
from src.models.train import TARGETS, RAIN

from src.agents.drift_metrics import (
    WINDOW_HOURS,
    assess_regression_drift,
    assess_classification_drift
)


HORIZON = timedelta(hours=24)


def completed_hour():
    return datetime.now(timezone.utc).replace(
        minute=0,
        second=0,
        microsecond=0
    ) - timedelta(hours=1)


def load_performance_specs(db):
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

        if metadata["family"] != record["family"]:
            raise ValueError("Model family mismatch")

        details = metadata["details"]

        spec = {
            "version": str(record["version"]),
            "family": record["family"],
            "run_id": details["run_id"],
            "validation": details["validation"]
        }

        if target == RAIN:
            spec["threshold"] = float(
                details["threshold"]
            )

        specs[target] = spec

    return specs


def evaluation_bounds(as_of):
    if as_of.tzinfo is None:
        raise ValueError("Timezone-aware timestamp required")

    as_of = as_of.astimezone(timezone.utc)

    if (
        as_of.minute != 0
        or as_of.second != 0
        or as_of.microsecond != 0
    ):
        raise ValueError("Hourly timestamp required")

    start = as_of - timedelta(
        hours=WINDOW_HOURS - 1
    )

    return start, as_of


def load_evaluation_data(db, as_of):
    start, end = evaluation_bounds(as_of)

    forecasts = list(
        db["forecasts"].find({
            "forecast_time": {
                "$gte": start,
                "$lte": end
            }
        }).sort("observation_time", 1)
    )

    if not forecasts:
        return [], {}

    targets = list(TARGETS) + [RAIN]

    projection = {
        "_id": 0,
        "time": 1,
        **{
            target: 1
            for target in targets
        }
    }

    rows = db["features"].find(
        {
            "time": {
                "$gte": start - HORIZON,
                "$lte": end - HORIZON
            }
        },
        projection
    )

    actuals = {}

    for row in rows:
        timestamp = row["time"]

        if timestamp in actuals:
            raise ValueError(
                "Duplicate actual target timestamp"
            )

        actuals[timestamp] = row

    seen = set()

    for forecast in forecasts:
        observation_time = forecast["observation_time"]
        forecast_time = forecast["forecast_time"]
        issued_at = forecast["issued_at"]

        if observation_time in seen:
            raise ValueError(
                "Duplicate forecast observation time"
            )

        seen.add(observation_time)

        if forecast["_id"] != observation_time:
            raise ValueError("Forecast ID mismatch")

        if forecast_time != observation_time + HORIZON:
            raise ValueError("Forecast horizon mismatch")

        if not start <= forecast_time <= end:
            raise ValueError("Forecast outside evaluation window")

        if not observation_time <= issued_at < forecast_time:
            raise ValueError("Invalid forecast issuance time")

    return forecasts, actuals


def read_actual(row, target):
    if row is None:
        return None

    value = row.get(target)

    if value is None:
        return None

    value = float(value)

    if not math.isfinite(value):
        return None

    return value


def evaluate_target(target, spec, forecasts, actuals):
    observed = []
    predicted = []

    version_matched = 0
    excluded_version = 0
    missing_actual = 0

    for forecast in forecasts:
        model = forecast["model_versions"][target]

        if str(model["version"]) != spec["version"]:
            excluded_version += 1
            continue

        if model["family"] != spec["family"]:
            raise ValueError("Forecast model family mismatch")

        version_matched += 1

        observation_time = forecast["observation_time"]

        actual = read_actual(
            actuals.get(observation_time),
            target
        )

        if actual is None:
            missing_actual += 1
            continue

        prediction = float(
            forecast["predictions"][target]
        )

        if not math.isfinite(prediction):
            raise ValueError(
                f"Invalid stored prediction: {target}"
            )

        if target == RAIN:
            forecast_threshold = float(
                forecast["summary"]["rain_threshold"]
            )

            if not math.isclose(
                forecast_threshold,
                spec["threshold"],
                rel_tol=1e-9,
                abs_tol=1e-12
            ):
                raise ValueError(
                    "Rain decision threshold mismatch"
                )

        observed.append(actual)
        predicted.append(prediction)

    if target == RAIN:
        result = assess_classification_drift(
            target,
            observed,
            predicted,
            validation_f1=spec["validation"]["F1"],
            decision_threshold=spec["threshold"]
        )

    else:
        result = assess_regression_drift(
            target,
            observed,
            predicted,
            validation_rmse=spec["validation"]["RMSE"]
        )

    result.update({
        "model_version": spec["version"],
        "model_family": spec["family"],
        "run_id": spec["run_id"],
        "total_mature_forecasts": len(forecasts),
        "version_matched": version_matched,
        "excluded_version": excluded_version,
        "missing_actual": missing_actual
    })

    return result


def evaluate_performance(db, as_of, specs=None):
    start, end = evaluation_bounds(as_of)

    if specs is None:
        specs = load_performance_specs(db)

    forecasts, actuals = load_evaluation_data(
        db,
        as_of
    )

    results = [
        evaluate_target(
            target,
            spec,
            forecasts,
            actuals
        )
        for target, spec in specs.items()
    ]

    return {
        "window_start": start,
        "window_end": end,
        "window_hours": WINDOW_HOURS,
        "mature_forecasts": len(forecasts),
        "actual_target_rows": len(actuals),
        "evaluated_models": len(results),
        "significant_models": [
            result["metric"]
            for result in results
            if (
                result["drift_detected"]
                and result["trigger_eligible"]
            )
        ],
        "results": results
    }


def main():
    client, db = connect()

    try:
        result = evaluate_performance(
            db,
            completed_hour()
        )

        print("\n===== LIVE MODEL PERFORMANCE =====")

        print(
            "Evaluation start:",
            result["window_start"]
        )

        print(
            "Evaluation end:",
            result["window_end"]
        )

        print(
            "Window hours:",
            result["window_hours"]
        )

        print(
            "Mature forecasts:",
            result["mature_forecasts"]
        )

        print(
            "Actual target rows:",
            result["actual_target_rows"]
        )

        print(
            "Models monitored:",
            result["evaluated_models"]
        )

        for model in result["results"]:
            print("\nTarget:", model["metric"])

            print(
                "Model:",
                model["model_family"]
            )

            print(
                "Version:",
                model["model_version"]
            )

            print(
                "Samples:",
                model["sample_count"]
            )

            print(
                "Excluded old versions:",
                model["excluded_version"]
            )

            print(
                "Missing actuals:",
                model["missing_actual"]
            )

            print(
                "Metric:",
                model["method"]
            )

            print(
                "Validation score:",
                model["reference_score"]
            )

            print(
                "Live score:",
                model["score"]
            )

            print(
                "Drift threshold:",
                model["threshold"]
            )

            print(
                "Status:",
                model["status"]
            )

        print(
            "\nSignificant model drift:",
            result["significant_models"]
        )

        print("Performance evaluation completed")
        print("No database records written")

    finally:
        client.close()


if __name__ == "__main__":
    main()