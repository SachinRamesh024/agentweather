import numpy as np
import pandas as pd
from prophet import Prophet

from src.models.train import TARGETS, split, reg_scores


def prepare(part, current, target=None):
    dates = pd.to_datetime(part.index, utc=True)
    dates = dates.tz_convert(None) + pd.Timedelta(hours=24)

    df = pd.DataFrame({
        "ds": dates,
        "current_value": part[current].to_numpy()
    })

    if target is not None:
        df["y"] = part[target].to_numpy()

    return df


def fit_model(train, target, current):
    yearly = current not in (
        "wind_speed_10m",
        "precipitation"
    )

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=yearly,
        uncertainty_samples=0
    )

    model.add_regressor("current_value")
    model.fit(prepare(train, current, target))

    return model


def predict(model, part, current):
    values = model.predict(
        prepare(part, current)
    )["yhat"].to_numpy()

    if current in (
        "us_aqi", "wind_speed_10m",
        "uv_index", "precipitation"
    ):
        values = np.maximum(values, 0)

    if current == "relative_humidity_2m":
        values = np.clip(values, 0, 100)

    if current in ("wind_dir_sin", "wind_dir_cos"):
        values = np.clip(values, -1, 1)

    return values


def main():
    df = pd.read_csv(
        "data/features.csv",
        parse_dates=["time"],
        index_col="time"
    ).dropna()

    train, val, test = split(df)

    parts = [
        ("validation", val),
        ("test", test)
    ]

    for name, part in (
        ("train", train),
        ("validation", val),
        ("test", test)
    ):
        print(
            f"{name}: {len(part)} rows "
            f"{part.index.min()} -> {part.index.max()}"
        )

    rows = []

    for target, current in TARGETS.items():
        print(f"\nTraining Prophet: {target}")

        model = fit_model(train, target, current)

        for name, part in parts:
            predictions = predict(model, part, current)

            rows.append({
                "target": target,
                "model": "Prophet",
                "split": name,
                **reg_scores(part[target], predictions)
            })

    results = pd.DataFrame(rows)
    results.to_csv(
        "data/results_prophet.csv",
        index=False
    )

    classical = pd.read_csv("data/results_sprint2.csv")
    combined = pd.concat(
        [classical, results],
        ignore_index=True
    )

    for name in ("validation", "test"):
        print(f"\n===== {name.upper()} RESULTS =====")

        subset = combined[combined["split"] == name]

        for target, group in subset.groupby(
            "target", sort=False
        ):
            print(f"\n{target}")
            print(
                group[["model", "RMSE", "MAE", "R2"]]
                .round(3)
                .to_string(index=False)
            )

    print("\n===== BEST MODEL ON VALIDATION =====")

    for target in TARGETS:
        group = combined[
            (combined["target"] == target)
            & (combined["split"] == "validation")
        ]

        best = group.loc[group["RMSE"].idxmin()]
        baseline = group[group["model"] == "naive_24h"].iloc[0]

        gain = (
            1 - best["RMSE"] / baseline["RMSE"]
        ) * 100 if baseline["RMSE"] else 0.0

        print(
            f"{target:34s} "
            f"{best['model']:13s} "
            f"R2={best['R2']:.3f} "
            f"RMSE improvement={gain:.1f}%"
        )

    print("\nSaved to data/results_prophet.csv")


if __name__ == "__main__":
    main()