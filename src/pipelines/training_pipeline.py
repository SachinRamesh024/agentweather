import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader

from src.agents.drift_snapshot import capture_snapshot
from src.database.storage import connect
from src.models.training_data import prepare_training_data
from src.models.train import TARGETS, RAIN, reg_scores, clf_scores
from src.models.statistical import fit_model
from src.models.deep_learning import (
    WeatherDataset,
    WeatherLSTM,
    train_model,
    set_seed,
    LOOKBACK,
    BATCH_SIZE,
    EPOCHS
)
from src.models.model_io import (
    pack_model,
    unpack_model,
    predict_artifact
)


def eligible_rows(raw, part, features):
    positions = raw.index.get_indexer(part.index)

    valid = np.isfinite(
        raw[features].to_numpy(dtype=float)
    ).all(axis=1)

    hourly = (
        raw.index.to_series().diff()
        == pd.Timedelta(hours=1)
    ).to_numpy()

    keep = []

    for pos in positions:
        start = pos - LOOKBACK + 1

        keep.append(
            start >= 0
            and valid[start:pos + 1].all()
            and hourly[start + 1:pos + 1].all()
        )

    selected = part.iloc[
        np.asarray(keep, dtype=bool)
    ]

    if selected.empty:
        raise ValueError("No eligible sequences")

    return selected


def fit_lstm(data, frames):
    set_seed()

    raw = data["raw"]
    features = data["features"]

    train = data["train"]

    x_scaler = StandardScaler().fit(
        train[features]
    )

    y_scaler = StandardScaler().fit(
        train[list(TARGETS)]
    )

    scaled = x_scaler.transform(
        raw[features]
    ).astype(np.float32)

    loaders = {}

    for name in ("train", "validation"):
        part = frames[name]

        positions = raw.index.get_indexer(
            part.index
        )

        regression = y_scaler.transform(
            part[list(TARGETS)]
        ).astype(np.float32)

        rain = part[RAIN].to_numpy(
            dtype=np.float32
        )

        dataset = WeatherDataset(
            scaled,
            positions,
            regression,
            rain
        )

        loaders[name] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(name == "train"),
            num_workers=0
        )

    model = WeatherLSTM(len(features))

    history = train_model(
        model,
        loaders["train"],
        loaders["validation"],
        EPOCHS
    )

    model.eval()

    return model, x_scaler, y_scaler, history


def regression_models():
    return {
        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            max_features=0.5,
            n_jobs=-1,
            random_state=42
        )
    }


def classification_models():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000
            )
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        )
    }


def choose_threshold(actual, probability):
    candidates = []

    for threshold in np.arange(0.01, 1.0, 0.01):
        threshold = round(float(threshold), 2)

        predicted = (
            probability >= threshold
        ).astype(int)

        scores = clf_scores(
            actual,
            predicted,
            probability
        )

        candidates.append({
            "threshold": threshold,
            **scores
        })

    result = pd.DataFrame(candidates)

    best = result.sort_values(
        ["F1", "Recall", "Precision"],
        ascending=False
    ).iloc[0]

    return float(best["threshold"])


def evaluate_candidate(
    target,
    family,
    raw,
    frames,
    **kwargs
):
    payload = pack_model(
        target=target,
        family=family,
        **kwargs
    )

    artifact = unpack_model(payload)

    predictions = {}

    for name in ("validation", "test"):
        predictions[name] = predict_artifact(
            artifact,
            raw,
            frames[name].index
        )

    threshold = 0.5

    if target == RAIN and family != "naive_24h":
        threshold = choose_threshold(
            frames["validation"][RAIN].astype(int),
            predictions["validation"]
        )

        payload = pack_model(
            target=target,
            family=family,
            threshold=threshold,
            **kwargs
        )

    metrics = {}

    for name in ("validation", "test"):
        actual = frames[name][target]
        predicted = predictions[name]

        if target == RAIN:
            metrics[name] = clf_scores(
                actual.astype(int),
                (predicted >= threshold).astype(int),
                predicted
            )

        else:
            metrics[name] = reg_scores(
                actual,
                predicted
            )

    return {
        "target": target,
        "family": family,
        "threshold": threshold,
        "metrics": metrics,
        "payload": payload
    }


def select_best(candidates, target):
    if target == RAIN:
        return max(
            candidates,
            key=lambda c: c["metrics"]["validation"]["F1"]
        )

    return min(
        candidates,
        key=lambda c: c["metrics"]["validation"]["RMSE"]
    )


def save_candidate(folder, candidate):
    target = candidate["target"]

    filename = f"{target}.bin"

    path = folder / filename
    path.write_bytes(candidate["payload"])

    return {
        "target": target,
        "family": candidate["family"],
        "threshold": candidate["threshold"],
        "metrics": candidate["metrics"],
        "artifact": filename,
        "size_bytes": len(candidate["payload"])
    }


def collect_metrics(candidates):
    rows = []

    for candidate in candidates:
        for name in ("validation", "test"):
            rows.append({
                "target": candidate["target"],
                "model": candidate["family"],
                "split": name,
                "threshold": candidate["threshold"],
                **candidate["metrics"][name]
            })

    return rows


def main():
    print("Loading MongoDB training data", flush=True)

    client, db = connect()

    try:
        data = prepare_training_data(db)

    finally:
        client.close()

    raw = data["raw"]
    features = data["features"]
    train = data["train"]

    print("\n===== DATASET METADATA =====")

    for key, value in data["metadata"].items():
        print(f"{key}: {value}")

    frames = {
        name: eligible_rows(
            raw,
            data[name],
            features
        )
        for name in ("train", "validation", "test")
    }

    print("\n===== COMMON EVALUATION SAMPLES =====")

    for name, part in frames.items():
        print(
            f"{name}: {len(part)} "
            f"out of {len(data[name])}"
        )

        if part[RAIN].nunique() != 2:
            raise ValueError(
                f"{name} must contain both rain classes"
            )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = Path("data/model_candidates") / run_id
    folder.mkdir(parents=True, exist_ok=False)

    print("\n===== TRAINING LSTM =====")

    lstm, x_scaler, y_scaler, history = fit_lstm(
        data,
        frames
    )

    history.to_csv(
        folder / "lstm_history.csv",
        index=False
    )

    lstm_args = {
        "model": lstm,
        "features": features,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "lookback": LOOKBACK
    }

    results = []
    selected = []

    for target, current in TARGETS.items():
        print(f"\n===== {target} =====", flush=True)

        candidates = []

        candidates.append(
            evaluate_candidate(
                target,
                "naive_24h",
                raw,
                frames
            )
        )

        for family, model in regression_models().items():
            print(f"Training {family}", flush=True)

            model.fit(
                train[features],
                train[target]
            )

            candidates.append(
                evaluate_candidate(
                    target,
                    family,
                    raw,
                    frames,
                    model=model,
                    features=features
                )
            )

        print("Training Prophet", flush=True)

        prophet = fit_model(
            train,
            target,
            current
        )

        candidates.append(
            evaluate_candidate(
                target,
                "Prophet",
                raw,
                frames,
                model=prophet,
                features=features
            )
        )

        candidates.append(
            evaluate_candidate(
                target,
                "LSTM",
                raw,
                frames,
                **lstm_args
            )
        )

        results.extend(
            collect_metrics(candidates)
        )

        best = select_best(
            candidates,
            target
        )

        selected.append(
            save_candidate(folder, best)
        )

        for candidate in candidates:
            score = candidate["metrics"]["validation"]

            print(
                f"{candidate['family']:15s} "
                f"RMSE={score['RMSE']:.4f} "
                f"MAE={score['MAE']:.4f} "
                f"R2={score['R2']:.4f}"
            )

        print(f"Selected: {best['family']}")

    print("\n===== RAIN CLASSIFICATION =====")

    candidates = [
        evaluate_candidate(
            RAIN,
            "naive_24h",
            raw,
            frames
        )
    ]

    for family, model in classification_models().items():
        print(f"Training {family}", flush=True)

        model.fit(
            train[features],
            train[RAIN].astype(int)
        )

        candidates.append(
            evaluate_candidate(
                RAIN,
                family,
                raw,
                frames,
                model=model,
                features=features
            )
        )

    candidates.append(
        evaluate_candidate(
            RAIN,
            "LSTM",
            raw,
            frames,
            **lstm_args
        )
    )

    results.extend(
        collect_metrics(candidates)
    )

    best = select_best(candidates, RAIN)

    selected.append(
        save_candidate(folder, best)
    )

    for candidate in candidates:
        score = candidate["metrics"]["validation"]

        print(
            f"{candidate['family']:20s} "
            f"Threshold={candidate['threshold']:.2f} "
            f"F1={score['F1']:.4f} "
            f"Recall={score['Recall']:.4f} "
            f"AUC={score['ROC_AUC']:.4f}"
        )

    print(f"Selected: {best['family']}")

    pd.DataFrame(results).to_csv(
        folder / "evaluation.csv",
        index=False
    )

    for name in ("validation", "test"):
        frames[name].index.to_frame(
            index=False
        ).to_csv(
            folder / f"{name}_timestamps.csv",
            index=False
        )

    total_bytes = sum(
        item["size_bytes"]
        for item in selected
    )

    manifest = {
        "run_id": run_id,
        "dataset": data["metadata"],
        "features": features,
        "evaluation_rows": {
            name: len(part)
            for name, part in frames.items()
        },
        "dependencies": {
            package: version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "joblib",
                "prophet",
                "torch"
            )
        },
        "selected_models": selected,
        "total_artifact_bytes": total_bytes
    }

    manifest["drift_reference"] = capture_snapshot(
        run_id, data["metadata"], features, frames
    )

    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print("\n===== FINAL MODEL SELECTION =====")

    for item in selected:
        metric = "F1" if item["target"] == RAIN else "RMSE"

        val = item["metrics"]["validation"][metric]
        test = item["metrics"]["test"][metric]

        print(
            f"{item['target']:34s} "
            f"{item['family']:20s} "
            f"Val {metric}={val:.4f} "
            f"Test {metric}={test:.4f} "
            f"Size={item['size_bytes'] / 1024:.2f} KB"
        )

    print(
        f"\nTotal model size: "
        f"{total_bytes / 1_000_000:.2f} MB"
    )

    print(f"Results saved to: {folder}")
    print("Unified training completed successfully")
    print("No models published to MongoDB yet")


if __name__ == "__main__":
    main()