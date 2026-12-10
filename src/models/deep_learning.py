import copy
import random
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.models.train import TARGETS, RAIN, split, reg_scores, clf_scores


SEED = 42
LOOKBACK = 24
HIDDEN_SIZE = 32
LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 128
EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.0005


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)


class WeatherDataset(Dataset):
    def __init__(self, features, positions, regression, rain):
        self.features = torch.from_numpy(features)
        self.positions = positions
        self.regression = torch.from_numpy(regression)
        self.rain = torch.from_numpy(rain)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        end = self.positions[idx]
        start = end - LOOKBACK + 1

        return (
            self.features[start:end + 1],
            self.regression[idx],
            self.rain[idx]
        )


class WeatherLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=HIDDEN_SIZE,
        layers=LAYERS,
        dropout=DROPOUT
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0,
            batch_first=True
        )

        self.shared = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.regression = nn.Linear(32, len(TARGETS))
        self.rain = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        hidden = self.shared(output[:, -1, :])

        return (
            self.regression(hidden),
            self.rain(hidden).squeeze(-1)
        )


def prepare_data():
    raw = pd.read_csv(
        "data/features.csv",
        parse_dates=["time"],
        index_col="time"
    ).sort_index()

    assert raw.index.is_unique

    feats = [
        c for c in raw.columns
        if not c.startswith("target_")
        and c != "was_imputed"
    ]

    target_cols = list(TARGETS)

    complete = raw.dropna()
    train, val, test = split(complete)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(train[feats])
    y_scaler.fit(train[target_cols])

    features = x_scaler.transform(
        raw[feats]
    ).astype(np.float32)

    valid_rows = np.isfinite(features).all(axis=1)

    hourly = (
        raw.index.to_series().diff()
        == pd.Timedelta(hours=1)
    ).to_numpy()

    datasets = {}
    frames = {}

    for name, part in (
        ("train", train),
        ("validation", val),
        ("test", test)
    ):
        positions = raw.index.get_indexer(part.index)
        keep = []

        for pos in positions:
            start = pos - LOOKBACK + 1

            if start < 0:
                keep.append(False)
                continue

            valid = (
                valid_rows[start:pos + 1].all()
                and hourly[start + 1:pos + 1].all()
            )

            keep.append(valid)

        keep = np.asarray(keep, dtype=bool)

        selected = part.iloc[keep]
        positions = positions[keep]

        assert len(selected) > 0

        regression = y_scaler.transform(
            selected[target_cols]
        ).astype(np.float32)

        rain = selected[RAIN].to_numpy(
            dtype=np.float32
        )

        datasets[name] = WeatherDataset(
            features,
            positions,
            regression,
            rain
        )

        frames[name] = selected

        print(
            f"{name}: {len(selected)} sequences "
            f"out of {len(part)} rows"
        )

        print(
            f"  {selected.index.min()} "
            f"-> {selected.index.max()}"
        )

    print(f"Features: {len(feats)}")
    print(f"Sequence length: {LOOKBACK}")

    return datasets, frames, y_scaler, feats


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None

    model.train(training)

    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for x, y, rain in loader:

            if training:
                optimizer.zero_grad()

            regression, rain_logits = model(x)

            reg_loss = mse(regression, y)
            rain_loss = bce(rain_logits, rain)

            loss = reg_loss + rain_loss

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            total_loss += loss.item() * len(x)
            total_samples += len(x)

    return total_loss / total_samples


def train_model(model, train_loader, val_loader, epochs):
    optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model, train_loader, optimizer
        )

        val_loss = run_epoch(
            model, val_loader
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train: {train_loss:.5f} | "
            f"Validation: {val_loss:.5f}",
            flush=True
        )

        if val_loss < best_loss - 0.0001:
            best_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch
            stale = 0

        else:
            stale += 1

        if stale >= PATIENCE:
            print("Early stopping triggered")
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint found")

    model.load_state_dict(best_state)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.5f}")

    return pd.DataFrame(history)


def predict(model, loader, y_scaler):
    model.eval()

    regression = []
    rain = []

    with torch.no_grad():
        for x, _, _ in loader:
            values, logits = model(x)

            regression.append(values.numpy())
            rain.append(torch.sigmoid(logits).numpy())

    regression = y_scaler.inverse_transform(
        np.concatenate(regression)
    )

    rain = np.concatenate(rain)

    for i, current in enumerate(TARGETS.values()):

        if current in (
            "us_aqi",
            "precipitation",
            "uv_index",
            "wind_speed_10m"
        ):
            regression[:, i] = np.maximum(
                regression[:, i], 0
            )

        elif current == "relative_humidity_2m":
            regression[:, i] = np.clip(
                regression[:, i], 0, 100
            )

        elif current in (
            "wind_dir_sin",
            "wind_dir_cos"
        ):
            regression[:, i] = np.clip(
                regression[:, i], -1, 1
            )

    return regression, rain


def evaluate(model, loaders, frames, y_scaler):
    rows = []
    rain_rows = []
    predictions = []

    for name in ("validation", "test"):
        part = frames[name]

        values, probabilities = predict(
            model, loaders[name], y_scaler
        )

        output = pd.DataFrame(index=part.index)
        output["split"] = name

        for i, (target, current) in enumerate(
            TARGETS.items()
        ):
            y = part[target]

            rows.append({
                "target": target,
                "model": "LSTM",
                "split": name,
                **reg_scores(y, values[:, i])
            })

            rows.append({
                "target": target,
                "model": "naive_24h",
                "split": name,
                **reg_scores(y, part[current])
            })

            output[target] = y
            output[f"pred_{target}"] = values[:, i]

        y = part[RAIN].astype(int)

        rain_rows.append({
            "model": "LSTM",
            "split": name,
            **clf_scores(
                y,
                (probabilities >= 0.5).astype(int),
                probabilities
            )
        })

        baseline = part["rain_last24h"].astype(int)

        rain_rows.append({
            "model": "naive_24h",
            "split": name,
            **clf_scores(y, baseline, baseline)
        })

        output[RAIN] = y
        output["rain_probability"] = probabilities

        predictions.append(output)

    return (
        pd.DataFrame(rows),
        pd.DataFrame(rain_rows),
        pd.concat(predictions)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=EPOCHS
    )

    args = parser.parse_args()

    set_seed()

    datasets, frames, y_scaler, feats = prepare_data()

    loaders = {
        name: DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(name == "train"),
            num_workers=0
        )
        for name, dataset in datasets.items()
    }

    model = WeatherLSTM(len(feats))

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Trainable parameters: {parameters:,}")

    history = train_model(
        model,
        loaders["train"],
        loaders["validation"],
        args.epochs
    )

    results, rain, predictions = evaluate(
        model, loaders, frames, y_scaler
    )

    history.to_csv(
        "data/lstm_history.csv",
        index=False
    )

    results.to_csv(
        "data/results_lstm.csv",
        index=False
    )

    rain.to_csv(
        "data/results_rain_lstm.csv",
        index=False
    )

    predictions.to_csv(
        "data/lstm_predictions.csv",
        index_label="time"
    )

    for name in ("validation", "test"):
        print(f"\n===== {name.upper()} RESULTS =====")

        subset = results[results["split"] == name]

        for target, group in subset.groupby(
            "target", sort=False
        ):
            print(f"\n{target}")

            print(
                group[["model", "RMSE", "MAE", "R2"]]
                .round(3)
                .to_string(index=False)
            )

    print("\n===== RAIN CLASSIFICATION =====")

    print(rain.round(3).to_string(index=False))

    print("\n===== VALIDATION RMSE IMPROVEMENT =====")

    for target in TARGETS:
        group = results[
            (results["target"] == target)
            & (results["split"] == "validation")
        ].set_index("model")

        baseline = group.loc["naive_24h", "RMSE"]
        lstm = group.loc["LSTM", "RMSE"]

        gain = (
            (1 - lstm / baseline) * 100
            if baseline else np.nan
        )

        print(f"{target:34s} {gain:+.2f}%")

    print("\nLSTM results saved successfully")


if __name__ == "__main__":
    main()