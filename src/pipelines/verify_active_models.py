from datetime import timedelta

import numpy as np
import pandas as pd

from src.database.storage import connect, load_rows
from src.database.registry import ModelRegistry
from src.models.train import TARGETS, RAIN
from src.models.model_io import unpack_model, predict_artifact


def main():
    client, db = connect()

    try:
        registry = ModelRegistry(db)

        active = registry.list_active()

        expected = set(TARGETS) | {RAIN}
        actual = {record["_id"] for record in active}

        if actual != expected:
            raise RuntimeError(
                "Active model set is incomplete"
            )

        print("Active model coverage: passed")
        print("Total active models:", len(active))

        latest = db["features"].find_one(
            {},
            {"time": 1},
            sort=[("time", -1)]
        )

        if latest is None:
            raise RuntimeError("No feature records found")

        end = latest["time"]
        start = end - timedelta(hours=95)

        print("\nLoading recent feature history", flush=True)

        raw = load_rows(
            db["features"],
            start=start,
            end=end
        )

        raw.index = pd.to_datetime(
            raw.index,
            utc=True
        )

        raw = raw.sort_index()

        stamp = raw.index[-1]

        forecast_time = stamp + pd.Timedelta(hours=24)

        print("History rows:", len(raw))
        print("Observation time:", stamp)
        print("Forecast target time:", forecast_time)

        predictions = {}

        print("\n===== ACTIVE MODEL INFERENCE =====")

        for record in active:
            target = record["_id"]

            print(f"\nLoading {target}", flush=True)

            payload, metadata = registry.load(
                record["version"]
            )

            artifact = unpack_model(payload)

            if artifact["target"] != target:
                raise ValueError("Model target mismatch")

            if artifact["family"] != record["family"]:
                raise ValueError("Model family mismatch")

            predicted = predict_artifact(
                artifact,
                raw,
                [stamp]
            )

            value = float(predicted[0])

            predictions[target] = value

            print("Family:", artifact["family"])
            print("Prediction:", round(value, 4))
            print("Artifact verification: passed")

            if target == RAIN:
                threshold = artifact["threshold"]

                print("Rain score:", round(value, 4))
                print("Threshold:", threshold)
                print(
                    "Rain predicted:",
                    value >= threshold
                )

        sin_value = predictions[
            "target_wind_dir_sin_24h"
        ]

        cos_value = predictions[
            "target_wind_dir_cos_24h"
        ]

        direction = (
            np.degrees(
                np.arctan2(sin_value, cos_value)
            ) + 360
        ) % 360

        print("\n===== FORECAST SUMMARY =====")

        print(
            "AQI:",
            round(predictions["target_us_aqi_24h"], 2)
        )

        print(
            "Temperature:",
            round(predictions["target_temperature_2m_24h"], 2),
            "C"
        )

        print(
            "Humidity:",
            round(
                predictions["target_relative_humidity_2m_24h"],
                2
            ),
            "%"
        )

        print(
            "Wind speed:",
            round(predictions["target_wind_speed_10m_24h"], 2),
            "km/h"
        )

        print(
            "Wind direction:",
            round(direction, 2),
            "degrees"
        )

        print(
            "UV Index:",
            round(predictions["target_uv_index_24h"], 2)
        )

        print(
            "Precipitation:",
            round(predictions["target_precipitation_24h"], 4),
            "mm"
        )

        print(
            "Rain score:",
            round(predictions[RAIN] * 100, 2),
            "%"
        )

        print("\nAll active model inference tests passed")
        print("No database records modified")

    finally:
        client.close()


if __name__ == "__main__":
    main()