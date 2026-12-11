import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.database.storage import connect
from src.pipelines.ingest import run
from src.features.engineering import RAW_COLUMNS


def utc_now():
    return datetime.now(timezone.utc)


def completed_hour():
    return (
        pd.Timestamp.now(tz="UTC").floor("h")
        - pd.Timedelta(hours=1)
    ).to_pydatetime()


def check_latest_data(db, hour):
    raw = db["raw_observations"].find_one(
        {"time": hour}
    )

    features = db["features"].find_one(
        {"time": hour}
    )

    if raw is None:
        raise RuntimeError(
            f"Raw observation missing for {hour}"
        )

    if features is None:
        raise RuntimeError(
            f"Feature row missing for {hour}"
        )

    missing_raw = [
        col for col in RAW_COLUMNS
        if raw.get(col) is None
        or not np.isfinite(float(raw[col]))
    ]

    if missing_raw:
        raise RuntimeError(
            f"Incomplete raw observation: {missing_raw}"
        )

    feature_columns = [
        col for col in features
        if col not in ("_id", "time", "was_imputed")
        and not col.startswith("target_")
    ]

    if len(feature_columns) != 78:
        raise RuntimeError(
            f"Expected 78 features, "
            f"found {len(feature_columns)}"
        )

    missing_features = [
        col for col in feature_columns
        if features.get(col) is None
        or not np.isfinite(float(features[col]))
    ]

    if missing_features:
        raise RuntimeError(
            f"Incomplete features: {missing_features}"
        )


def main(force=False):
    client, db = connect()

    try:
        hour = completed_hour()

        runs = db["pipeline_runs"]

        runs.create_index(
            "hour",
            unique=True
        )

        print(f"Current UTC time: {utc_now()}")
        print(f"Required observation hour: {hour}")

        latest = db["features"].find_one(
            {},
            {"time": 1},
            sort=[("time", -1)]
        )

        if latest:
            age = (
                hour - latest["time"]
            ).total_seconds() / 3600

            print(f"Latest stored hour: {latest['time']}")
            print(f"Data lag: {max(age, 0):.1f} hours")

        previous = runs.find_one({"hour": hour})

        if (
            previous
            and previous.get("status") == "success"
            and not force
        ):
            print("This hour is already processed.")
            print("Skipping duplicate ingestion.")
            check_latest_data(db, hour)
            return hour

        started = utc_now()

        runs.update_one(
            {"hour": hour},
            {
                "$set": {
                    "status": "running",
                    "started_at": started
                },
                "$inc": {"attempts": 1},
                "$unset": {
                    "error": "",
                    "finished_at": ""
                }
            },
            upsert=True
        )

        try:
            print("Starting hourly ingestion", flush=True)

            run(end=hour)

            check_latest_data(db, hour)

            finished = utc_now()

            runs.update_one(
                {"hour": hour},
                {
                    "$set": {
                        "status": "success",
                        "finished_at": finished,
                        "duration_seconds": (
                            finished - started
                        ).total_seconds()
                    }
                }
            )

            print("Latest observation verified")
            print("All 78 input features available")
            print("Hourly pipeline completed successfully")
            return hour

        except Exception as exc:
            finished = utc_now()

            runs.update_one(
                {"hour": hour},
                {
                    "$set": {
                        "status": "failed",
                        "finished_at": finished,
                        "duration_seconds": (
                            finished - started
                        ).total_seconds(),
                        "error": type(exc).__name__
                    }
                }
            )

            print("Hourly pipeline failed")
            raise

    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true"
    )

    args = parser.parse_args()

    main(force=args.force)
