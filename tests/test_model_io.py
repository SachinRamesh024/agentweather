import numpy as np
import pandas as pd
import torch

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.train import TARGETS, RAIN
from src.models.deep_learning import WeatherLSTM
from src.models.statistical import fit_model, predict

from src.models.model_io import (
    pack_model,
    unpack_model,
    predict_artifact
)


def check(
    raw,
    stamps,
    expected,
    target,
    family,
    model=None,
    **kwargs
):
    payload = pack_model(
        target=target,
        family=family,
        model=model,
        **kwargs
    )

    artifact = unpack_model(payload)

    actual = predict_artifact(
        artifact,
        raw,
        stamps
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-5
    )

    print(
        f"{family:20s} | "
        f"{target:34s} | "
        f"{len(payload) / 1024:.2f} KB | passed"
    )


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)

    n = 96
    hours = np.arange(n)

    raw = pd.DataFrame(
        index=pd.date_range(
            "2025-01-01",
            periods=n,
            freq="h",
            tz="UTC"
        )
    )

    raw["temperature_2m"] = (
        25 + 5 * np.sin(hours / 24 * 2 * np.pi)
    )

    raw["precipitation"] = (
        hours % 5 == 0
    ).astype(float)

    raw["rain_last24h"] = (
        hours % 3 == 0
    ).astype(int)

    raw[RAIN] = (
        hours % 4 == 0
    ).astype(int)

    targets = list(TARGETS)

    for i, target in enumerate(targets):
        raw[target] = (
            i + 2 + np.sin(hours / 10)
        )

    features = [
        "temperature_2m",
        "precipitation"
    ]

    x = raw[features]

    target = "target_temperature_2m_24h"

    stamps = raw.index[-3:]

    print("===== MODEL ARTIFACT TESTS =====")

    check(
        raw,
        stamps,
        raw.loc[stamps, "temperature_2m"],
        target,
        "naive_24h"
    )

    models = {
        "Ridge": Ridge(),
        "RandomForest": RandomForestRegressor(
            n_estimators=5,
            random_state=42
        )
    }

    for family, model in models.items():
        model.fit(x, raw[target])

        check(
            raw,
            stamps,
            model.predict(x.loc[stamps]),
            target,
            family,
            model=model,
            features=features
        )

    classifiers = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=5,
            random_state=42
        )
    }

    for family, model in classifiers.items():
        model.fit(x, raw[RAIN])

        check(
            raw,
            stamps,
            model.predict_proba(x.loc[stamps])[:, 1],
            RAIN,
            family,
            model=model,
            features=features
        )

    rain_target = "target_precipitation_24h"

    prophet = fit_model(
        raw.iloc[:-3],
        rain_target,
        "precipitation"
    )

    expected = predict(
        prophet,
        raw.loc[stamps],
        "precipitation"
    )

    check(
        raw,
        stamps,
        expected,
        rain_target,
        "Prophet",
        model=prophet,
        features=features
    )

    x_scaler = StandardScaler().fit(x)
    y_scaler = StandardScaler().fit(raw[targets])

    model = WeatherLSTM(
        input_size=len(features),
        hidden_size=32,
        layers=2,
        dropout=0.3
    )

    model.eval()

    scaled = x_scaler.transform(
        x
    ).astype(np.float32)

    sequences = np.stack([
        scaled[pos - 23:pos + 1]
        for pos in range(n - 3, n)
    ])

    with torch.no_grad():
        regression, logits = model(
            torch.from_numpy(sequences)
        )

    restored = y_scaler.inverse_transform(
        regression.numpy()
    )

    check(
        raw,
        stamps,
        restored[:, targets.index(target)],
        target,
        "LSTM",
        model=model,
        features=features,
        x_scaler=x_scaler,
        y_scaler=y_scaler
    )

    check(
        raw,
        stamps,
        torch.sigmoid(logits).numpy(),
        RAIN,
        "LSTM",
        model=model,
        features=features,
        x_scaler=x_scaler,
        y_scaler=y_scaler
    )

    print("\nAll model artifact tests passed")


if __name__ == "__main__":
    main()