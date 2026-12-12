import math

import numpy as np
import pandas as pd
import shap

from src.models.model_io import predict_artifact, clip_predictions
from src.models.train import TARGETS, RAIN

GROUPS = {
    "Air quality and pollutants": ("us_aqi", "pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"),
    "Temperature and humidity": ("temperature_2m", "relative_humidity_2m", "heat_humidity"),
    "Wind": ("wind_speed", "wind_dir"),
    "Precipitation and rain": ("precipitation", "rain_last24h"),
    "UV index": ("uv_index",),
    "Surface pressure": ("surface_pressure",),
    "Calendar and time": ("hour", "day_of_week", "month"),
}


def feature_groups(features):
    groups = {}
    for i, name in enumerate(features):
        matches = [group for group, prefixes in GROUPS.items()
                   if any(name == prefix or name.startswith(prefix + '_') for prefix in prefixes)]
        if len(matches) != 1:
            raise ValueError(f"Unclassified or ambiguous feature: {name}")
        groups.setdefault(matches[0], []).append(i)
    return groups


def reference_inputs(history, features, lookback):
    frame = history[features]
    stamp = frame.index[-1]
    actual = frame.tail(lookback)
    if (len(actual) != lookback or not np.isfinite(actual.to_numpy()).all()
            or not actual.index.equals(pd.date_range(end=stamp, periods=lookback, freq='h'))):
        raise ValueError("Incomplete forecast sequence")
    earlier = frame.iloc[:-lookback]
    if lookback == 1:
        # Keep the reference separate from the forecast's 24-hour input window.
        earlier = frame.iloc[:-24]
        valid = earlier[np.isfinite(earlier.to_numpy()).all(axis=1)]
        if len(valid) < 3:
            raise ValueError("Insufficient reference rows")
        indices = np.linspace(0, len(valid) - 1, min(16, len(valid)), dtype=int)
        reference = valid.iloc[indices]
        return actual.to_numpy(), reference.to_numpy()[:, None, :], list(reference.index)
    windows, ends = [], []
    for end in range(len(earlier), lookback - 1, -lookback):
        part = earlier.iloc[end-lookback:end]
        if (np.isfinite(part.to_numpy()).all() and part.index.equals(
                pd.date_range(end=part.index[-1], periods=lookback, freq='h'))):
            windows.append(part.to_numpy())
            ends.append(part.index[-1])
    if not windows:
        raise ValueError("No complete earlier reference sequence")
    return actual.to_numpy(), np.stack(windows), ends


def predict_batch(artifact, windows, stamp):
    family = artifact['family']
    target = artifact['target']
    features = artifact['features']
    if family == 'LSTM':
        # The model reads stored feature values, not the index itself. Synthetic
        # consecutive indices allow independent windows to use production inference.
        count, length, width = windows.shape
        index = pd.date_range('2000-01-01', periods=count*length, freq='h', tz='UTC')
        raw = pd.DataFrame(windows.reshape(-1, width), index=index, columns=features)
        return predict_artifact(artifact, raw, index[length-1::length])
    frame = pd.DataFrame(windows[:, -1, :], columns=features)
    if family == 'naive_24h':
        column = 'rain_last24h' if target == RAIN else TARGETS[target]
        values = frame[column].to_numpy()
    elif family in ('Ridge', 'RandomForest', 'LogisticRegression'):
        model = artifact['model']
        values = model.predict_proba(frame)[:, 1] if target == RAIN else model.predict(frame)
    elif family == 'Prophet':
        from src.models.statistical import predict
        frame.index = pd.DatetimeIndex([stamp] * len(frame))
        values = predict(artifact['model'], frame, TARGETS[target])
    else:
        raise ValueError(f"Unsupported model family: {family}")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite explanation prediction")
    return clip_predictions(target, values)


def exact_group_shap(predict, actual, background, groups):
    names = list(groups)
    if not names or len(names) > 7:
        raise ValueError("Unexpected number of feature groups")
    reference_count = len(background)
    def evaluate(masks):
        masks = np.asarray(masks)
        output = []
        for start in range(0, len(masks), 32):
            batch = masks[start:start+32]
            mixed = np.repeat(background[None, :, :, :], len(batch), axis=0)
            for i, name in enumerate(names):
                selected = np.flatnonzero(batch[:, i] > 0.5)
                for row in selected:
                    mixed[row][:, :, groups[name]] = actual[:, groups[name]][None, :, :]
            values = np.asarray(predict(mixed.reshape(-1, *actual.shape)), dtype=float)
            if values.shape != (len(batch)*reference_count,) or not np.isfinite(values).all():
                raise ValueError("Invalid coalition predictions")
            output.extend(values.reshape(len(batch), reference_count).mean(axis=1))
        return np.asarray(output)
    masker = shap.maskers.Independent(np.zeros((1, len(names))))
    explanation = shap.Explainer(evaluate, masker, algorithm='exact', feature_names=names)(
        np.ones((1, len(names))))
    return float(np.asarray(explanation.base_values).reshape(-1)[0]), np.asarray(explanation.values[0], dtype=float)


def explain_target(artifact, history, recorded_prediction):
    target, family = artifact['target'], artifact['family']
    if family in ('naive_24h', 'Prophet'):
        features = ['rain_last24h' if target == RAIN else TARGETS[target]]
    else:
        features = list(artifact['features'])
    if not features or len(features) != len(set(features)):
        raise ValueError("Invalid model features")
    artifact = {**artifact, 'features': features}
    stamp = history.index[-1]
    lookback = artifact['lookback'] if family == 'LSTM' else 1
    actual, background, ends = reference_inputs(history, features, lookback)
    replay = float(predict_artifact(artifact, history, [stamp])[0])
    if not math.isclose(replay, recorded_prediction, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError(f"Recorded forecast cannot be reproduced: {target}")
    predict = lambda windows: predict_batch(artifact, windows, stamp)
    predicted = float(predict(actual[None, :, :])[0])
    if not math.isclose(predicted, replay, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("Explanation inference differs from production inference")
    groups = feature_groups(features)
    base, values = exact_group_shap(predict, actual, background, groups)
    if not np.isfinite(values).all() or not math.isfinite(base):
        raise ValueError("Invalid SHAP values")
    residual = recorded_prediction - (base + float(values.sum()))
    if not math.isclose(base + float(values.sum()), recorded_prediction, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError(f"SHAP additivity failed: {target}")
    contributions = [{"group": name, "shap_value": float(value),
                      "features": [features[i] for i in groups[name]]}
                     for name, value in zip(groups, values)]
    contributions.sort(key=lambda row: abs(row['shap_value']), reverse=True)
    return {"target": target, "family": family, "method": "exact_grouped_shap",
            "output_space": "rain_score" if target == RAIN else "forecast_units",
            "prediction": float(recorded_prediction), "replayed_prediction": replay,
            "base_value": base, "additivity_residual": residual, "lookback_hours": lookback,
            "reference_count": len(background), "reference_end_times": [t.isoformat() for t in ends],
            "contributions": contributions}
