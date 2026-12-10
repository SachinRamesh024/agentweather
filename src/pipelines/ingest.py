import argparse

import pandas as pd

from src.data_fetching.backfill import (
    LAT, LON, WEATHER_VARS, AIR_VARS,
    ARCHIVE_URL, FORECAST_URL, AIR_URL,
    get_json, to_frame
)
from src.features.engineering import build_features, RAW_COLUMNS
from src.database.storage import connect, setup_indexes, save_rows, load_rows
from src.data_fetching.openweather import fetch_secondary, fuse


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


def collect_secondary(db):
    collection = db.secondary_observations
    collection.create_index("time", unique=True)

    incoming = fetch_secondary()

    if not incoming.empty:
        previous = load_rows(
            collection,
            start=incoming.index.min(),
            end=incoming.index.max()
        )

        if not previous.empty:
            incoming = incoming.combine_first(previous)

        inserted, matched = save_rows(collection, incoming)

        print(f"Secondary rows inserted: {inserted}")
        print(f"Secondary rows matched: {matched}")
    else:
        print("No new secondary readings")

def fetch_data(start, end):
    index = pd.date_range(start, end, freq="h", name="time")

    try:
        print("Fetching weather data")
        weather = fetch_weather(start, end)
    except Exception as e:
        print(f"Weather fetch failed: {type(e).__name__}")
        weather = pd.DataFrame(
            index=index, columns=WEATHER_VARS, dtype=float
        )

    try:
        print("Fetching air quality data")
        air = fetch_air(start, end)
    except Exception as e:
        print(f"Air quality fetch failed: {type(e).__name__}")
        air = pd.DataFrame(
            index=index, columns=AIR_VARS, dtype=float
        )

    raw = weather.join(air, how="outer")
    raw = raw[~raw.index.duplicated(keep="last")]

    return raw.reindex(index=index, columns=RAW_COLUMNS)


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
            start = existing.index.max() - pd.Timedelta(hours=48)
        else:
            start = pd.Timestamp("2025-01-01", tz="UTC")

        if start > end:
            raise ValueError("Start time is after end time")

        print(f"Fetching: {start} -> {end}")

        collect_secondary(db)

        incoming = fetch_data(start, end)

        if not existing.empty:
            previous = existing.reindex(incoming.index)
            incoming = previous.combine_first(incoming)

        secondary = load_rows(
            db.secondary_observations,
            start=start,
            end=end
        )

        incoming, replaced = fuse(incoming, secondary)

        if end not in incoming.index:
            raise RuntimeError("Latest hour is missing")

        missing = incoming.loc[end].isna().sum()

        print(f"Missing values in latest hour: {missing}")

        if incoming.loc[end].isna().all():
            raise RuntimeError("No data available for latest hour")

        print(f"Values filled by OpenWeather: {replaced.sum().sum()}")

        if incoming.dropna(how="all").empty:
            raise RuntimeError("No valid data received")

        db.source_usage.create_index("time", unique=True)

        for stamp, row in replaced.iterrows():
            columns = row.index[row].tolist()

            if columns:
                db.source_usage.update_one(
                    {"time": stamp.to_pydatetime()},
                    {"$addToSet": {
                        "openweather_fields": {"$each": columns}
                    }},
                    upsert=True
                )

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