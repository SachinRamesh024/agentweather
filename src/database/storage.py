import os

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, ReplaceOne, ASCENDING

load_dotenv()


def connect():
    uri = os.environ["MONGODB_URI"]
    db_name = os.getenv("MONGODB_DB", "agentweather")

    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=10000,
        tz_aware=True
    )
    return client, client[db_name]


def setup_indexes(db):
    for name in ("raw_observations", "features"):
        db[name].create_index(
            [("time", ASCENDING)],
            unique=True
        )


def save_rows(collection, df, batch_size=500):
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "time"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    df = df.reset_index()
    df = df.astype(object).where(df.notna(), None)

    inserted = 0
    matched = 0

    for start in range(0, len(df), batch_size):
        batch = df.iloc[start:start + batch_size]
        operations = []

        for row in batch.to_dict("records"):
            row["time"] = row["time"].to_pydatetime()

            operations.append(
                ReplaceOne(
                    {"time": row["time"]},
                    row,
                    upsert=True
                )
            )

        result = collection.bulk_write(
            operations,
            ordered=False
        )

        inserted += result.upserted_count
        matched += result.matched_count

    return inserted, matched


def load_rows(collection, start=None, end=None):
    query = {}

    if start is not None:
        query.setdefault("time", {})["$gte"] = (
            pd.to_datetime(start, utc=True).to_pydatetime()
        )

    if end is not None:
        query.setdefault("time", {})["$lte"] = (
            pd.to_datetime(end, utc=True).to_pydatetime()
        )

    rows = list(
        collection.find(query, {"_id": 0}).sort("time", ASCENDING)
    )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    return df.set_index("time").sort_index()


def upload_history():
    raw = pd.read_csv(
        "data/raw_history.csv",
        parse_dates=["time"],
        index_col="time"
    )

    features = pd.read_csv(
        "data/features.csv",
        parse_dates=["time"],
        index_col="time"
    )

    client, db = connect()

    try:
        setup_indexes(db)

        for name, df in (
            ("raw_observations", raw),
            ("features", features)
        ):
            inserted, matched = save_rows(db[name], df)

            print(name)
            print("  Inserted:", inserted)
            print("  Matched:", matched)
            print("  Total:", db[name].count_documents({}))

    finally:
        client.close()


if __name__ == "__main__":
    upload_history()