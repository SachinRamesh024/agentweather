import numpy as np
import pandas as pd

from src.database.storage import connect, load_rows
from src.models.train import TARGETS, RAIN, split


def get_feature_columns(df):
    return [
        col for col in df.columns
        if not col.startswith("target_")
        and col != "was_imputed"
    ]


def load_training_data(db):
    df = load_rows(db["features"])

    if df.empty:
        raise ValueError("Feature collection is empty")

    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()

    if not df.index.is_unique:
        raise ValueError("Duplicate timestamps detected")

    if not (df.index == df.index.floor("h")).all():
        raise ValueError("Non-hourly timestamps detected")

    targets = list(TARGETS) + [RAIN]

    required = targets + list(TARGETS.values()) + [
        "rain_last24h", "was_imputed"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    features = get_feature_columns(df)

    if len(features) != 78:
        raise ValueError(
            f"Expected 78 features, found {len(features)}"
        )

    numeric = features + targets

    df[numeric] = df[numeric].apply(
        pd.to_numeric, errors="coerce"
    )

    df[numeric] = df[numeric].replace(
        [np.inf, -np.inf], np.nan
    )

    return df, features, targets


def prepare_training_data(db):
    df, features, targets = load_training_data(db)

    ready = df.dropna(
        subset=features + targets + ["was_imputed"]
    ).copy()

    if len(ready) < 1000:
        raise ValueError(
            "Insufficient complete training samples"
        )

    if not ready[RAIN].isin([0, 1]).all():
        raise ValueError("Invalid rain target values")

    train, val, test = split(ready)

    if any(part.empty for part in (train, val, test)):
        raise ValueError("Empty dataset split")

    gap = pd.Timedelta(hours=24)

    if train.index.max() + gap >= val.index.min():
        raise ValueError("Training boundary leakage")

    if val.index.max() + gap >= test.index.min():
        raise ValueError("Validation boundary leakage")

    if ready.index.max() + gap > df.index.max():
        raise ValueError("Incomplete forecast targets")

    metadata = {
        "total_rows": len(df),
        "complete_rows": len(ready),
        "feature_count": len(features),
        "target_count": len(targets),
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "excluded_boundary_rows": (
            len(ready) - len(train) - len(val) - len(test)
        ),
        "data_start": df.index.min().isoformat(),
        "data_end": df.index.max().isoformat(),
        "latest_complete": ready.index.max().isoformat(),
        "rain_share_train": float(train[RAIN].mean()),
        "rain_share_validation": float(val[RAIN].mean()),
        "rain_share_test": float(test[RAIN].mean())
    }

    return {
        "raw": df,
        "features": features,
        "targets": targets,
        "train": train,
        "validation": val,
        "test": test,
        "metadata": metadata
    }


def main():
    client, db = connect()

    try:
        data = prepare_training_data(db)

        print("===== TRAINING DATA =====")

        for key, value in data["metadata"].items():
            print(f"{key}: {value}")

        print("\n===== DATASET SPLITS =====")

        for name in ("train", "validation", "test"):
            part = data[name]

            print(
                f"{name}: {len(part)} rows | "
                f"{part.index.min()} -> "
                f"{part.index.max()}"
            )

        print("\n===== VALIDATION CHECKS =====")
        print("Feature schema: passed")
        print("Timestamp uniqueness: passed")
        print("Hourly timestamp alignment: passed")
        print("Missing value filtering: passed")
        print("Chronological splitting: passed")
        print("Forecast horizon checks: passed")

        print("\nTraining data preparation successful")

    finally:
        client.close()


if __name__ == "__main__":
    main()