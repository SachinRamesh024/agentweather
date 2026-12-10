import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.train import RAIN, split, clf_scores


FILES = {
    "LSTM_initial": "data/lstm_predictions_initial.csv",
    "LSTM_tuned": "data/lstm_predictions.csv"
}


def classical_predictions():
    df = pd.read_csv(
        "data/features.csv",
        parse_dates=["time"],
        index_col="time"
    ).dropna()

    feats = [
        c for c in df.columns
        if not c.startswith("target_")
        and c != "was_imputed"
    ]

    train, val, test = split(df)

    models = {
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

    files = {}

    for name, model in models.items():
        print(f"Training {name}", flush=True)

        model.fit(
            train[feats],
            train[RAIN].astype(int)
        )

        rows = []

        for split_name, part in (
            ("validation", val),
            ("test", test)
        ):
            probability = model.predict_proba(
                part[feats]
            )[:, 1]

            rows.append(pd.DataFrame({
                "time": part.index,
                "split": split_name,
                RAIN: part[RAIN].to_numpy(),
                "rain_probability": probability
            }))

        path = f"data/rain_predictions_{name}.csv"

        pd.concat(rows).to_csv(
            path,
            index=False
        )

        files[name] = path

    return files


def main():
    rows = []
    searches = []

    files = {**FILES, **classical_predictions()}

    for model, path in files.items():
        df = pd.read_csv(path)

        val = df[df["split"] == "validation"]
        test = df[df["split"] == "test"]

        candidates = []

        for threshold in np.arange(0.01, 1.0, 0.01):
            threshold = round(float(threshold), 2)

            probability = val["rain_probability"]
            actual = val[RAIN].astype(int)

            predicted = (
                probability >= threshold
            ).astype(int)

            scores = clf_scores(
                actual, predicted, probability
            )

            candidates.append({
                "model": model,
                "threshold": threshold,
                **scores
            })

        search = pd.DataFrame(candidates)

        best = search.sort_values(
            ["F1", "Recall", "Precision"],
            ascending=False
        ).iloc[0]

        threshold = float(best["threshold"])

        searches.append(search)

        print(f"\n{model}")
        print(f"Best threshold: {threshold:.2f}")

        for name, part in (
            ("validation", val),
            ("test", test)
        ):
            probability = part["rain_probability"]

            actual = part[RAIN].astype(int)

            predicted = (
                probability >= threshold
            ).astype(int)

            rows.append({
                "model": model,
                "split": name,
                "threshold": threshold,
                **clf_scores(
                    actual, predicted, probability
                )
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        "data/results_rain_thresholds.csv",
        index=False
    )

    pd.concat(searches).to_csv(
        "data/rain_threshold_search.csv",
        index=False
    )

    classical = pd.read_csv(
        "data/results_rain_sprint2.csv"
    )

    classical = classical[
        classical["model"] == "naive_24h"
    ].copy()

    classical["threshold"] = 0.5

    combined = pd.concat(
        [classical, results],
        ignore_index=True
    )

    columns = [
        "model", "threshold", "F1",
        "Precision", "Recall", "ROC_AUC"
    ]

    for name in ("validation", "test"):
        print(f"\n===== {name.upper()} RESULTS =====")

        part = combined[
            combined["split"] == name
        ]

        print(
            part[columns]
            .round(3)
            .to_string(index=False)
        )

    print("\n===== BEST MODEL ON VALIDATION =====")

    validation = combined[
        combined["split"] == "validation"
    ]

    best = validation.sort_values(
        ["F1", "Recall", "Precision"],
        ascending=False
    ).iloc[0]

    print(f"Model: {best['model']}")
    print(f"Threshold: {best['threshold']:.2f}")
    print(f"F1: {best['F1']:.3f}")
    print(f"Precision: {best['Precision']:.3f}")
    print(f"Recall: {best['Recall']:.3f}")
    print(f"ROC-AUC: {best['ROC_AUC']:.3f}")

    print("\nRain threshold results saved")


if __name__ == "__main__":
    main()