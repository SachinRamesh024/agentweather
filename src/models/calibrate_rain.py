import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.database.storage import connect
from src.database.registry import ModelRegistry
from src.models.training_data import load_training_data
from src.models.train import RAIN
from src.models.model_io import unpack_model, predict_artifact
from src.pipelines.publish_models import read_timestamps


EPSILON = 1e-6
MIN_CLASS_ROWS = 10


def logit_scores(probabilities):
    probabilities = np.asarray(
        probabilities, dtype=float
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid rain probabilities")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Probabilities outside valid range")

    probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


def apply_calibration(probabilities, coefficient, intercept):
    logits = logit_scores(probabilities).ravel()

    calibrated_logits = (
        coefficient * logits + intercept
    )

    calibrated_logits = np.clip(
        calibrated_logits, -700, 700
    )

    return 1 / (1 + np.exp(-calibrated_logits))


def probability_metrics(actual, predicted):
    return {
        "Brier": float(
            brier_score_loss(actual, predicted)
        ),
        "LogLoss": float(
            log_loss(
                actual,
                predicted,
                labels=[0, 1]
            )
        ),
        "MeanProbability": float(
            np.mean(predicted)
        ),
        "ObservedRainRate": float(
            np.mean(actual)
        )
    }


def sufficient_classes(actual):
    positives = int((actual == 1).sum())
    negatives = int((actual == 0).sum())

    return (
        positives >= MIN_CLASS_ROWS
        and negatives >= MIN_CLASS_ROWS
    )


def print_metrics(name, metrics):
    print(f"\n{name}")

    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    args = parser.parse_args()

    folder = Path(args.folder)

    manifest = json.loads(
        (folder / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    validation = read_timestamps(
        folder, "validation"
    )

    test = read_timestamps(
        folder, "test"
    )

    if (
        validation.max() + pd.Timedelta(hours=24)
        >= test.min()
    ):
        raise ValueError(
            "Validation and test periods overlap"
        )

    client, db = connect()

    try:
        registry = ModelRegistry(db)

        active = registry.get_active(RAIN)

        if active is None:
            raise RuntimeError(
                "No active rain model"
            )

        version = active["version"]

        payload, metadata = registry.load(version)

        if (
            metadata["details"]["run_id"]
            != manifest["run_id"]
        ):
            raise RuntimeError(
                "Active model and training run do not match"
            )

        artifact = unpack_model(payload)

        raw, features, targets = load_training_data(db)

        cutoff = pd.Timestamp(
            manifest["dataset"]["data_end"]
        )

        raw = raw.loc[:cutoff]

    finally:
        client.close()

    if artifact["target"] != RAIN:
        raise ValueError("Incorrect model target")

    if artifact["family"] == "naive_24h":
        raise RuntimeError(
            "Active rain model is the naive baseline"
        )

    split_position = int(len(validation) * 0.70)

    calibration_fit = validation[:split_position]
    calibration_check = validation[split_position:]

    calibration_fit = calibration_fit[
        calibration_fit + pd.Timedelta(hours=24)
        < calibration_check.min()
    ]

    print("===== RAIN CALIBRATION =====")

    print("Model:", artifact["family"])
    print("Version:", version)
    print("Classification threshold:", artifact["threshold"])

    print("Calibration fit rows:", len(calibration_fit))
    print("Calibration check rows:", len(calibration_check))
    print("Test rows:", len(test))

    y_fit = raw.loc[calibration_fit, RAIN].astype(int)
    y_check = raw.loc[calibration_check, RAIN].astype(int)
    y_test = raw.loc[test, RAIN].astype(int)

    print("Fit positive samples:", int(y_fit.sum()))
    print("Check positive samples:", int(y_check.sum()))
    print("Test positive samples:", int(y_test.sum()))

    if not sufficient_classes(y_fit):
        raise RuntimeError(
            "Insufficient calibration fit class samples"
        )

    if not sufficient_classes(y_check):
        raise RuntimeError(
            "Insufficient calibration check class samples"
        )

    p_fit = predict_artifact(
        artifact, raw, calibration_fit
    )

    p_check = predict_artifact(
        artifact, raw, calibration_check
    )

    p_test = predict_artifact(
        artifact, raw, test
    )

    calibrator = LogisticRegression(
        C=1.0,
        max_iter=2000
    )

    calibrator.fit(
        logit_scores(p_fit),
        y_fit
    )

    coefficient = float(
        calibrator.coef_[0][0]
    )

    intercept = float(
        calibrator.intercept_[0]
    )

    calibrated_check = apply_calibration(
        p_check,
        coefficient,
        intercept
    )

    calibrated_test = apply_calibration(
        p_test,
        coefficient,
        intercept
    )

    check_before = probability_metrics(
        y_check, p_check
    )

    check_after = probability_metrics(
        y_check, calibrated_check
    )

    test_before = probability_metrics(
        y_test, p_test
    )

    test_after = probability_metrics(
        y_test, calibrated_test
    )

    print_metrics(
        "Calibration check - before",
        check_before
    )

    print_metrics(
        "Calibration check - after",
        check_after
    )

    print_metrics(
        "Test - before",
        test_before
    )

    print_metrics(
        "Test - after",
        test_after
    )

    selected = bool(
        coefficient > 0
        and check_after["Brier"] < check_before["Brier"]
    )

    print("\n===== CALIBRATION DECISION =====")

    print("Coefficient:", coefficient)
    print("Intercept:", intercept)

    if selected:
        print("Decision: select sigmoid calibration")

    else:
        print("Decision: retain original scores")

    report = {
        "run_id": manifest["run_id"],
        "model_version": str(version),
        "family": artifact["family"],
        "method": "sigmoid",
        "selected": selected,
        "coefficient": coefficient,
        "intercept": intercept,
        "classification_threshold": artifact["threshold"],
        "calibration_fit_rows": len(calibration_fit),
        "calibration_check_rows": len(calibration_check),
        "test_rows": len(test),
        "calibration_check_before": check_before,
        "calibration_check_after": check_after,
        "test_before": test_before,
        "test_after": test_after
    }

    output = Path(
        "reports/operational/rain_calibration.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nReport saved:", output)
    print("Rain calibration evaluation completed")
    print("Active model was not modified")


if __name__ == "__main__":
    main()