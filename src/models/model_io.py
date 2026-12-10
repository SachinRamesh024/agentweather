import io

import joblib
import numpy as np
import pandas as pd

from src.models.train import TARGETS, RAIN


SCHEMA_VERSION = 1


def pack_model(
    target,
    family,
    model=None,
    features=None,
    x_scaler=None,
    y_scaler=None,
    threshold=0.5,
    lookback=24
):
    if target not in list(TARGETS) + [RAIN]:
        raise ValueError(f"Unknown target: {target}")

    artifact = {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "family": family,
        "features": list(features) if features is not None else [],
        "threshold": float(threshold)
    }

    if family == "naive_24h":
        pass

    elif family in (
        "Ridge",
        "RandomForest",
        "LogisticRegression"
    ):
        artifact["model"] = model

    elif family == "Prophet":
        from prophet.serialize import model_to_json

        artifact["model_json"] = model_to_json(model)

    elif family == "LSTM":
        import torch

        if x_scaler is None or y_scaler is None:
            raise ValueError("LSTM scalers are required")

        weights = io.BytesIO()

        torch.save(
            model.state_dict(),
            weights
        )

        artifact["weights"] = weights.getvalue()

        artifact["architecture"] = {
            "input_size": model.lstm.input_size,
            "hidden_size": model.lstm.hidden_size,
            "layers": model.lstm.num_layers,
            "dropout": model.shared[-1].p
        }

        artifact["lookback"] = int(lookback)
        artifact["x_scaler"] = x_scaler
        artifact["y_scaler"] = y_scaler
        artifact["regression_targets"] = list(TARGETS)

    else:
        raise ValueError(f"Unknown model family: {family}")

    buffer = io.BytesIO()

    joblib.dump(
        artifact,
        buffer,
        compress=3
    )

    return buffer.getvalue()


def unpack_model(payload):
    artifact = joblib.load(
        io.BytesIO(payload)
    )

    if artifact["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported model schema")

    family = artifact["family"]

    if family == "Prophet":
        from prophet.serialize import model_from_json

        artifact["model"] = model_from_json(
            artifact["model_json"]
        )

    elif family == "LSTM":
        import torch

        from src.models.deep_learning import WeatherLSTM

        if artifact["regression_targets"] != list(TARGETS):
            raise ValueError("LSTM target schema mismatch")

        model = WeatherLSTM(
            **artifact["architecture"]
        )

        state = torch.load(
            io.BytesIO(artifact["weights"]),
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state)
        model.eval()

        artifact["model"] = model

    return artifact


def clip_predictions(target, values):
    values = np.asarray(values, dtype=float)

    if target == RAIN:
        return np.clip(values, 0, 1)

    current = TARGETS[target]

    if current in (
        "us_aqi",
        "wind_speed_10m",
        "uv_index",
        "precipitation"
    ):
        return np.maximum(values, 0)

    if current == "relative_humidity_2m":
        return np.clip(values, 0, 100)

    if current in ("wind_dir_sin", "wind_dir_cos"):
        return np.clip(values, -1, 1)

    return values


def lstm_predict(artifact, raw, stamps):
    import torch

    features = artifact["features"]
    lookback = artifact["lookback"]

    positions = raw.index.get_indexer(stamps)

    if (positions < lookback - 1).any():
        raise ValueError("Insufficient LSTM history")

    windows = (
        positions[:, None]
        - np.arange(lookback - 1, -1, -1)
    )

    hourly = (
        raw.index.to_series().diff()
        == pd.Timedelta(hours=1)
    ).to_numpy()

    if not hourly[windows[:, 1:]].all():
        raise ValueError("Non-consecutive LSTM sequence")

    values = raw[features].to_numpy(
        dtype=float
    )[windows]

    if not np.isfinite(values).all():
        raise ValueError("Missing LSTM input features")

    flat = pd.DataFrame(
        values.reshape(-1, len(features)),
        columns=features
    )

    scaled = artifact["x_scaler"].transform(
        flat
    ).astype(np.float32)

    scaled = scaled.reshape(
        len(stamps),
        lookback,
        len(features)
    )

    model = artifact["model"]
    target = artifact["target"]

    model.eval()

    outputs = []

    with torch.inference_mode():
        for start in range(0, len(scaled), 256):
            batch = torch.from_numpy(
                scaled[start:start + 256]
            )

            regression, logits = model(batch)

            if target == RAIN:
                prediction = torch.sigmoid(
                    logits
                ).numpy()

            else:
                restored = artifact[
                    "y_scaler"
                ].inverse_transform(
                    regression.numpy()
                )

                index = artifact[
                    "regression_targets"
                ].index(target)

                prediction = restored[:, index]

            outputs.append(prediction)

    return np.concatenate(outputs)


def predict_artifact(artifact, raw, timestamps):
    raw = raw.copy(deep=False)

    raw.index = pd.to_datetime(
        raw.index, utc=True
    )

    raw = raw.sort_index()

    if not raw.index.is_unique:
        raise ValueError("Duplicate input timestamps")

    stamps = pd.DatetimeIndex(
        pd.to_datetime(timestamps, utc=True)
    )

    if len(stamps) == 0:
        raise ValueError("No prediction timestamps")

    if not stamps.isin(raw.index).all():
        raise ValueError("Prediction timestamp missing")

    part = raw.loc[stamps]

    family = artifact["family"]
    target = artifact["target"]

    if family == "naive_24h":
        column = (
            "rain_last24h"
            if target == RAIN
            else TARGETS[target]
        )

        values = part[column].to_numpy()

    elif family in (
        "Ridge",
        "RandomForest",
        "LogisticRegression"
    ):
        model = artifact["model"]
        x = part[artifact["features"]]

        if not np.isfinite(
            x.to_numpy(dtype=float)
        ).all():
            raise ValueError("Incomplete prediction features")

        if target == RAIN:
            values = model.predict_proba(x)[:, 1]

        else:
            values = model.predict(x)

    elif family == "Prophet":
        from src.models.statistical import predict

        values = predict(
            artifact["model"],
            part,
            TARGETS[target]
        )

    elif family == "LSTM":
        values = lstm_predict(
            artifact,
            raw,
            stamps
        )

    else:
        raise ValueError(f"Unknown model family: {family}")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite predictions")

    return clip_predictions(target, values)