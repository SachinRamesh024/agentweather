import numpy as np


DRIFT_VERSION = "1.0"

WINDOW_HOURS = 168
MIN_DATA_ROWS = 168
MIN_MODEL_ROWS = 48
MIN_CLASS_ROWS = 10

PSI_WARNING = 0.10
PSI_SIGNIFICANT = 0.25

RMSE_MULTIPLIER = 1.5
F1_MULTIPLIER = 0.70

PSI_EPSILON = 0.0001

CALENDAR_FEATURES = {
    "hour",
    "day_of_week",
    "month",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
}


def finite_array(values):
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError("Expected one-dimensional values")

    if not np.isfinite(array).all():
        raise ValueError("Nonfinite values detected")

    return array


def bin_counts(values, edges):
    positions = np.searchsorted(
        edges,
        values,
        side="left"
    )

    return np.bincount(
        positions,
        minlength=len(edges) + 1
    )


def build_psi_reference(values, bins=10):
    values = finite_array(values)

    if len(values) < 2:
        raise ValueError("Insufficient reference values")

    if bins < 2:
        raise ValueError("At least two bins required")

    unique = np.unique(values)

    if len(unique) <= bins:
        edges = unique

    else:
        edges = np.unique(
            np.quantile(
                values,
                np.linspace(0, 1, bins + 1)
            )
        )

    lower_edge = np.nextafter(
        values.min(),
        -np.inf
    )

    edges = np.unique(
        np.concatenate(([lower_edge], edges))
    )

    edges = edges[np.isfinite(edges)]

    counts = bin_counts(values, edges)

    return {
        "edges": edges.tolist(),
        "counts": counts.tolist(),
        "sample_count": len(values)
    }


def smooth_proportions(counts):
    counts = finite_array(counts)

    if (counts < 0).any() or counts.sum() <= 0:
        raise ValueError("Invalid bin counts")

    proportions = counts / counts.sum()

    proportions = proportions + PSI_EPSILON

    return proportions / proportions.sum()


def calculate_psi(reference, recent_values):
    recent = finite_array(recent_values)

    if len(recent) == 0:
        raise ValueError("Recent values are empty")

    edges = finite_array(reference["edges"])

    expected_counts = finite_array(
        reference["counts"]
    )

    if len(expected_counts) != len(edges) + 1:
        raise ValueError("Invalid reference bins")

    if not (np.diff(edges) > 0).all():
        raise ValueError("Reference edges must increase")

    actual_counts = bin_counts(
        recent,
        edges
    )

    expected = smooth_proportions(
        expected_counts
    )

    actual = smooth_proportions(
        actual_counts
    )

    score = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return max(0.0, float(score))


def psi_status(score):
    if not np.isfinite(score) or score < 0:
        raise ValueError("Invalid PSI score")

    if score >= PSI_SIGNIFICANT:
        return "significant"

    if score >= PSI_WARNING:
        return "warning"

    return "stable"


def assess_data_drift(feature, reference, recent_values):
    recent = finite_array(recent_values)

    result = {
        "metric": feature,
        "drift_type": "data",
        "method": "PSI",
        "sample_count": len(recent),
        "reference_count": reference["sample_count"],
        "score": None,
        "threshold": PSI_SIGNIFICANT,
        "warning_threshold": PSI_WARNING,
        "status": "insufficient_data",
        "trigger_eligible": feature not in CALENDAR_FEATURES,
        "drift_detected": False
    }

    if len(recent) < MIN_DATA_ROWS:
        return result

    score = calculate_psi(
        reference,
        recent
    )

    status = psi_status(score)

    result.update({
        "score": score,
        "status": status,
        "drift_detected": status == "significant"
    })

    return result


def assess_regression_drift(
    target,
    actual,
    predicted,
    validation_rmse
):
    actual = finite_array(actual)
    predicted = finite_array(predicted)

    if len(actual) != len(predicted):
        raise ValueError("Prediction length mismatch")

    validation_rmse = float(validation_rmse)

    if not np.isfinite(validation_rmse) or validation_rmse < 0:
        raise ValueError("Invalid validation RMSE")

    threshold = validation_rmse * RMSE_MULTIPLIER

    result = {
        "metric": target,
        "drift_type": "model",
        "method": "RMSE",
        "sample_count": len(actual),
        "reference_score": validation_rmse,
        "score": None,
        "threshold": threshold,
        "mae": None,
        "status": "insufficient_data",
        "trigger_eligible": True,
        "drift_detected": False
    }

    if len(actual) < MIN_MODEL_ROWS:
        return result

    errors = actual - predicted

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    mae = float(
        np.mean(np.abs(errors))
    )

    detected = rmse > threshold

    result.update({
        "score": rmse,
        "mae": mae,
        "status": (
            "significant" if detected else "stable"
        ),
        "drift_detected": detected
    })

    return result


def assess_classification_drift(
    target,
    actual,
    scores,
    validation_f1,
    decision_threshold
):
    actual = finite_array(actual)
    scores = finite_array(scores)

    if len(actual) != len(scores):
        raise ValueError("Prediction length mismatch")

    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Invalid binary targets")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid classification scores")

    validation_f1 = float(validation_f1)
    decision_threshold = float(decision_threshold)

    if not 0 <= validation_f1 <= 1:
        raise ValueError("Invalid validation F1")

    if not 0 <= decision_threshold <= 1:
        raise ValueError("Invalid decision threshold")

    positive = int(np.sum(actual == 1))
    negative = int(np.sum(actual == 0))

    threshold = validation_f1 * F1_MULTIPLIER

    result = {
        "metric": target,
        "drift_type": "model",
        "method": "F1",
        "sample_count": len(actual),
        "positive_samples": positive,
        "negative_samples": negative,
        "reference_score": validation_f1,
        "decision_threshold": decision_threshold,
        "score": None,
        "threshold": threshold,
        "precision": None,
        "recall": None,
        "status": "insufficient_data",
        "trigger_eligible": True,
        "drift_detected": False
    }

    if (
        len(actual) < MIN_MODEL_ROWS
        or positive < MIN_CLASS_ROWS
        or negative < MIN_CLASS_ROWS
    ):
        return result

    predicted = (
        scores >= decision_threshold
    ).astype(int)

    tp = int(np.sum(
        (actual == 1) & (predicted == 1)
    ))

    fp = int(np.sum(
        (actual == 0) & (predicted == 1)
    ))

    fn = int(np.sum(
        (actual == 1) & (predicted == 0)
    ))

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    denominator = 2 * tp + fp + fn

    f1 = 2 * tp / denominator if denominator else 0.0

    detected = f1 < threshold

    if validation_f1 == 0:
        status = "unavailable_reference"

    else:
        status = (
            "significant" if detected else "stable"
        )

    result.update({
        "score": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "status": status,
        "trigger_eligible": validation_f1 > 0,
        "drift_detected": detected
    })

    return result