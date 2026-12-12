import argparse
import json
from datetime import datetime, timedelta, timezone
from time import perf_counter

import numpy as np
import pandas as pd
from pymongo.errors import DuplicateKeyError

from src.database.storage import connect, load_rows
from src.database.registry import ModelRegistry
from src.models.train import TARGETS, RAIN
from src.models.model_io import unpack_model, predict_artifact
from src.models.training_data import get_feature_columns
from src.explainability.snapshot import capture_history


HORIZON = 24
HISTORY_HOURS = 96


def utc_now():
    return datetime.now(timezone.utc)


def completed_hour():
    return (
        utc_now().replace(
            minute=0,
            second=0,
            microsecond=0
        )
        - timedelta(hours=1)
    )


def build_summary(predictions, rain_threshold):
    sin_value = predictions["target_wind_dir_sin_24h"]
    cos_value = predictions["target_wind_dir_cos_24h"]

    magnitude = float(
        np.hypot(sin_value, cos_value)
    )

    direction = None

    if magnitude >= 1e-6:
        direction = float(
            (np.degrees(
                np.arctan2(sin_value, cos_value)
            ) + 360) % 360
        )

    rain_score = predictions[RAIN]

    return {
        "us_aqi": predictions["target_us_aqi_24h"],
        "temperature_2m": predictions[
            "target_temperature_2m_24h"
        ],
        "relative_humidity_2m": predictions[
            "target_relative_humidity_2m_24h"
        ],
        "wind_speed_10m": predictions[
            "target_wind_speed_10m_24h"
        ],
        "wind_direction_10m": direction,
        "wind_vector_magnitude": magnitude,
        "uv_index": predictions["target_uv_index_24h"],
        "precipitation": predictions[
            "target_precipitation_24h"
        ],
        "rain_score": rain_score,
        "rain_threshold": rain_threshold,
        "rain_predicted": rain_score >= rain_threshold
    }


def generate_forecast(db, save=True, observation_time=None):
    started = perf_counter()

    if observation_time is None:
        observation_time = completed_hour()
    else:
        if observation_time.utcoffset() is None:
            raise ValueError("Observation time must be timezone-aware")
        observation_time = observation_time.astimezone(timezone.utc)
        if observation_time != observation_time.replace(
            minute=0, second=0, microsecond=0
        ):
            raise ValueError("Observation time must be an exact UTC hour")
        if observation_time > completed_hour():
            raise ValueError("Observation hour is not completed")

    forecast_time = observation_time + timedelta(
        hours=HORIZON
    )

    collection = db["forecasts"]

    if save:
        existing = collection.find_one(
            {"_id": observation_time}
        )

        if existing is not None:
            print("Forecast already exists")
            return existing, False

    start = observation_time - timedelta(
        hours=HISTORY_HOURS - 1
    )

    raw = load_rows(
        db["features"],
        start=start,
        end=observation_time
    )

    if raw.empty:
        raise RuntimeError("No feature history available")

    raw.index = pd.to_datetime(raw.index, utc=True)
    raw = raw.sort_index()

    if not raw.index.is_unique:
        raise RuntimeError("Duplicate feature timestamps")

    stamp = pd.Timestamp(observation_time)

    if raw.index[-1] != stamp:
        raise RuntimeError(
            "Latest completed hour is missing. "
            "Run ingestion first."
        )

    features = get_feature_columns(raw)

    if len(features) != 78:
        raise RuntimeError("Unexpected feature schema")

    current = raw.loc[stamp, features]

    if not np.isfinite(
        current.to_numpy(dtype=float)
    ).all():
        raise RuntimeError("Incomplete input features")

    print("Observation time:", observation_time)
    print("Forecast target time:", forecast_time)
    print("History rows:", len(raw))
    print("Input features:", len(features))

    registry = ModelRegistry(db)
    active = registry.list_active()

    expected = set(TARGETS) | {RAIN}
    actual = {record["_id"] for record in active}

    if actual != expected:
        raise RuntimeError("Active model set is incomplete")

    predictions = {}
    baseline_predictions = {}
    model_versions = {}

    rain_threshold = None

    print("\n===== GENERATING FORECAST =====")

    for record in active:
        target = record["_id"]

        payload, metadata = registry.load(
            record["version"]
        )

        artifact = unpack_model(payload)

        if artifact["target"] != target:
            raise RuntimeError("Model target mismatch")

        if artifact["family"] != record["family"]:
            raise RuntimeError("Model family mismatch")

        value = float(
            predict_artifact(
                artifact,
                raw,
                [stamp]
            )[0]
        )

        if not np.isfinite(value):
            raise RuntimeError(
                f"Invalid prediction: {target}"
            )

        predictions[target] = value

        baseline_column = (
            "rain_last24h"
            if target == RAIN
            else TARGETS[target]
        )

        baseline = float(
            raw.loc[stamp, baseline_column]
        )

        if not np.isfinite(baseline):
            raise RuntimeError(
                f"Invalid baseline: {target}"
            )

        baseline_predictions[target] = baseline

        model_versions[target] = {
            "version": str(record["version"]),
            "family": record["family"]
        }

        if target == RAIN:
            rain_threshold = float(
                artifact["threshold"]
            )

            if not 0 <= value <= 1:
                raise RuntimeError("Invalid rain score")

            if not 0 <= rain_threshold <= 1:
                raise RuntimeError("Invalid rain threshold")

            if baseline not in (0, 1):
                raise RuntimeError("Invalid rain baseline")

        print(
            f"{target} | "
            f"{record['family']} | "
            f"{value:.4f}",
            flush=True
        )

    if rain_threshold is None:
        raise RuntimeError("Rain threshold missing")

    summary = build_summary(
        predictions,
        rain_threshold
    )

    issued_at = utc_now()

    if issued_at >= forecast_time:
        raise RuntimeError("Forecast target has expired")

    document = {
        "_id": observation_time,
        "observation_time": observation_time,
        "forecast_time": forecast_time,
        "issued_at": issued_at,
        "horizon_hours": HORIZON,
        "lead_time_hours": (
            forecast_time - issued_at
        ).total_seconds() / 3600,
        "rain_window_start": observation_time
        + timedelta(hours=1),
        "rain_window_end": forecast_time,
        "history_rows": len(raw),
        "input_features": {
            name: float(current[name])
            for name in features
        },
        "input_history": capture_history(raw, features, observation_time),
        "predictions": predictions,
        "baseline_predictions": baseline_predictions,
        "model_versions": model_versions,
        "summary": summary,
        "duration_seconds": round(
            perf_counter() - started, 3
        )
    }

    if not save:
        return document, False

    try:
        collection.insert_one(document)
        return document, True

    except DuplicateKeyError:
        existing = collection.find_one(
            {"_id": observation_time}
        )

        if existing is None:
            raise

        return existing, False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    args = parser.parse_args()

    client, db = connect()

    try:
        document, created = generate_forecast(
            db,
            save=not args.dry_run
        )

        print("\n===== FORECAST SUMMARY =====")

        print(
            json.dumps(
                document["summary"],
                indent=2,
                allow_nan=False
            )
        )

        print("\n===== FORECAST DETAILS =====")

        print(
            "Observation time:",
            document["observation_time"]
        )

        print(
            "Forecast time:",
            document["forecast_time"]
        )

        print("Issued at:", document["issued_at"])

        print(
            "Lead time:",
            round(document["lead_time_hours"], 2),
            "hours"
        )

        print(
            "Models used:",
            len(document["model_versions"])
        )

        print(
            "Features recorded:",
            len(document["input_features"])
        )

        print(
            "Duration:",
            document["duration_seconds"],
            "seconds"
        )

        if args.dry_run:
            print("\nDry run completed successfully")
            print("No forecast records written")

        elif created:
            print("\nForecast saved successfully")

        else:
            print("\nExisting forecast retained")
            print("No duplicate forecast created")

    finally:
        client.close()


if __name__ == "__main__":
    main()
