import argparse

import pandas as pd

from src.backfill import (
    LAT, LON, WEATHER_VARS, AIR_VARS,
    ARCHIVE_URL, FORECAST_URL, AIR_URL,
    get_json, to_frame
)
from src.features import build_features, RAW_COLUMNS
from src.storage import connect, setup_indexes, save_rows, load_rows


def fetch_range(url, variables, start, end):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC"
    }

    df = to_frame(get_json(url, params))
    df.index = pd.to_datetime(df.index, utc=True)
    return df.loc[start:end]


def fetch_weather(start, end):
    cutoff = (
        pd.Timestamp.now(tz="UTC").normalize()
        - pd.Timedelta(days=7)
    )

    frames = []

    if start < cutoff:
        archive_end = min(
            end, cutoff - pd.Timedelta(hours=1)
        )
        frames.append(
            fetch_range(
                ARCHIVE_URL, WEATHER_VARS,
                start, archive_end
            )
        )

    if end >= cutoff:
        frames.append(
            fetch_range(
                FORECAST_URL, WEATHER_VARS,
                max(start, cutoff), end
            )
        )

    return pd.concat(frames).sort_index()


def fetch_air(start, end):
    frames = []
    current = start

    while current <= end:
        chunk_end = min(
            current.normalize()
            + pd.Timedelta(days=89, hours=23),
            end
        )

        frames.append(
            fetch_range(
                AIR_URL, AIR_VARS,
                current, chunk_end
            )
        )

        current = chunk_end + pd.Timedelta(hours=1)

    return pd.concat(frames).sort_index()


def fetch_data(start, end):
    print("Fetching weather data")
    weather = fetch_weather(start, end)

    print("Fetching air quality data")
    air = fetch_air(start, end)

    raw = weather.join(air, how="outer")
    raw = raw[~raw.index.duplicated(keep="last")]

    index = pd.date_range(start, end, freq="h", name="time")
    return raw.reindex(index)[RAW_COLUMNS]


def run(start=None, end=None):
    latest = (
        pd.Timestamp.now(tz="UTC").floor("h")
        - pd.Timedelta(hours=1)
    )

    end = min(
        pd.to_datetime(end, utc=True) if end else latest,
        latest
    ).floor("h")

    client, db = connect()

    try:
        setup_indexes(db)

        existing = load_rows(db.raw_observations)

        if start:
            start = pd.to_datetime(start, utc=True).floor("h")
        elif not existing.empty:
            start = existing.index.max() - pd.Timedelta(hours=6)
        else:
            start = pd.Timestamp("2025-01-01", tz="UTC")

        if start > end:
            raise ValueError("Start time is after end time")

        print(f"Fetching: {start} -> {end}")

        incoming = fetch_data(start, end)

        if incoming.dropna(how="all").empty:
            raise RuntimeError("No valid data received")

        if not existing.empty:
            previous = existing.reindex(incoming.index)
            incoming = previous.combine_first(incoming)

        inserted, matched = save_rows(
            db.raw_observations, incoming
        )

        print(f"Raw rows inserted: {inserted}")
        print(f"Raw rows matched: {matched}")

        raw = load_rows(db.raw_observations)

        print("Generating features")
        features = build_features(raw)
        features.index = pd.to_datetime(
            features.index, utc=True
        )

        update_from = start - pd.Timedelta(hours=24)
        updated = features.loc[update_from:]

        inserted, matched = save_rows(db.features, updated)

        print(f"Feature rows inserted: {inserted}")
        print(f"Feature rows matched: {matched}")

        print("Total raw rows:", db.raw_observations.count_documents({}))
        print("Total feature rows:", db.features.count_documents({}))
        print("Latest timestamp:", raw.index.max())
        print("Complete training rows:", len(features.dropna()))

    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()

    run(args.start, args.end)


if __name__ == "__main__":
    main()