import unittest

import numpy as np

from src.agents.drift_metrics import (
    build_psi_reference,
    calculate_psi,
    psi_status,
    assess_data_drift,
    assess_regression_drift,
    assess_classification_drift,
    MIN_DATA_ROWS,
    MIN_MODEL_ROWS
)


class DriftMetricsTests(unittest.TestCase):

    def setUp(self):
        self.values = np.linspace(
            0, 100, 1000
        )

        self.reference = build_psi_reference(
            self.values
        )

    def test_identical_distribution(self):
        score = calculate_psi(
            self.reference,
            self.values
        )

        self.assertAlmostEqual(score, 0.0)

    def test_shifted_distribution(self):
        score = calculate_psi(
            self.reference,
            self.values + 100
        )

        self.assertGreater(score, 0.25)

    def test_same_distribution_different_sample_size(self):
        score = calculate_psi(
            self.reference,
            np.tile(self.values, 2)
        )

        self.assertAlmostEqual(score, 0.0)

    def test_constant_reference_stable(self):
        reference = build_psi_reference(
            np.zeros(1000)
        )

        score = calculate_psi(
            reference,
            np.zeros(168)
        )

        self.assertAlmostEqual(score, 0.0)

    def test_constant_reference_shifted(self):
        reference = build_psi_reference(
            np.zeros(1000)
        )

        for value in [-1, 1]:
            with self.subTest(value=value):
                score = calculate_psi(
                    reference,
                    np.full(168, value)
                )

                self.assertGreater(score, 0.25)

    def test_zero_inflated_reference(self):
        values = np.concatenate([
            np.zeros(900),
            np.linspace(0.1, 10, 100)
        ])

        reference = build_psi_reference(values)

        score = calculate_psi(
            reference,
            values
        )

        self.assertAlmostEqual(score, 0.0)

        shifted = calculate_psi(
            reference,
            np.ones(168)
        )

        self.assertGreater(shifted, 0.25)

    def test_invalid_reference_values(self):
        for values in [
            [],
            [1],
            [1, float("nan")],
            [1, float("inf")]
        ]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    build_psi_reference(values)

    def test_invalid_recent_values(self):
        for values in [
            [],
            [float("nan")],
            [float("inf")]
        ]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    calculate_psi(
                        self.reference,
                        values
                    )

    def test_psi_thresholds(self):
        cases = [
            (0.0, "stable"),
            (0.099, "stable"),
            (0.10, "warning"),
            (0.249, "warning"),
            (0.25, "significant"),
            (1.0, "significant")
        ]

        for score, expected in cases:
            with self.subTest(score=score):
                self.assertEqual(
                    psi_status(score),
                    expected
                )

    def test_data_drift_insufficient_samples(self):
        result = assess_data_drift(
            "us_aqi",
            self.reference,
            np.ones(MIN_DATA_ROWS - 1)
        )

        self.assertEqual(
            result["status"],
            "insufficient_data"
        )

        self.assertIsNone(result["score"])

        self.assertFalse(
            result["drift_detected"]
        )

    def test_data_drift_stable(self):
        result = assess_data_drift(
            "us_aqi",
            self.reference,
            self.values
        )

        self.assertEqual(
            result["status"],
            "stable"
        )

    def test_data_drift_detected(self):
        result = assess_data_drift(
            "us_aqi",
            self.reference,
            self.values + 100
        )

        self.assertEqual(
            result["status"],
            "significant"
        )

        self.assertTrue(
            result["drift_detected"]
        )

        self.assertTrue(
            result["trigger_eligible"]
        )

    def test_calendar_feature_exclusion(self):
        result = assess_data_drift(
            "month",
            self.reference,
            self.values + 100
        )

        self.assertTrue(
            result["drift_detected"]
        )

        self.assertFalse(
            result["trigger_eligible"]
        )

    def test_regression_stable(self):
        actual = np.zeros(48)
        predicted = np.full(48, 5.0)

        result = assess_regression_drift(
            "target_us_aqi_24h",
            actual,
            predicted,
            validation_rmse=8.0
        )

        self.assertAlmostEqual(
            result["score"], 5.0
        )

        self.assertAlmostEqual(
            result["threshold"], 12.0
        )

        self.assertEqual(
            result["status"],
            "stable"
        )

    def test_regression_drift(self):
        result = assess_regression_drift(
            "target_us_aqi_24h",
            np.zeros(48),
            np.full(48, 15.0),
            validation_rmse=8.0
        )

        self.assertTrue(
            result["drift_detected"]
        )

        self.assertAlmostEqual(
            result["mae"], 15.0
        )

    def test_regression_threshold_boundary(self):
        result = assess_regression_drift(
            "target_us_aqi_24h",
            np.zeros(48),
            np.full(48, 12.0),
            validation_rmse=8.0
        )

        self.assertFalse(
            result["drift_detected"]
        )

    def test_regression_insufficient_samples(self):
        result = assess_regression_drift(
            "target_us_aqi_24h",
            np.zeros(MIN_MODEL_ROWS - 1),
            np.ones(MIN_MODEL_ROWS - 1),
            validation_rmse=8.0
        )

        self.assertEqual(
            result["status"],
            "insufficient_data"
        )

    def test_regression_zero_reference(self):
        result = assess_regression_drift(
            "target_precipitation_24h",
            np.zeros(48),
            np.zeros(48),
            validation_rmse=0.0
        )

        self.assertFalse(
            result["drift_detected"]
        )

    def test_regression_invalid_inputs(self):
        cases = [
            ([1, 2], [1], 8.0),
            ([1], [1], -1.0),
            ([1], [1], float("nan")),
            ([float("nan")], [1], 8.0)
        ]

        for actual, predicted, reference in cases:
            with self.subTest(reference=reference):
                with self.assertRaises(ValueError):
                    assess_regression_drift(
                        "target_us_aqi_24h",
                        actual,
                        predicted,
                        reference
                    )

    def test_classification_stable(self):
        actual = np.array(
            [0] * 38 + [1] * 10
        )

        scores = actual.astype(float)

        result = assess_classification_drift(
            "target_rain_next24h",
            actual,
            scores,
            validation_f1=0.6,
            decision_threshold=0.23
        )

        self.assertAlmostEqual(
            result["score"], 1.0
        )

        self.assertEqual(
            result["status"], "stable"
        )

    def test_classification_drift(self):
        actual = np.array(
            [0] * 38 + [1] * 10
        )

        result = assess_classification_drift(
            "target_rain_next24h",
            actual,
            np.zeros(48),
            validation_f1=0.6,
            decision_threshold=0.23
        )

        self.assertAlmostEqual(
            result["score"], 0.0
        )

        self.assertTrue(
            result["drift_detected"]
        )

    def test_classification_insufficient_classes(self):
        actual = np.array(
            [0] * 47 + [1]
        )

        result = assess_classification_drift(
            "target_rain_next24h",
            actual,
            np.zeros(48),
            validation_f1=0.6,
            decision_threshold=0.23
        )

        self.assertEqual(
            result["status"],
            "insufficient_data"
        )

        self.assertFalse(
            result["drift_detected"]
        )

    def test_classification_zero_reference(self):
        actual = np.array(
            [0] * 38 + [1] * 10
        )

        result = assess_classification_drift(
            "target_rain_next24h",
            actual,
            np.zeros(48),
            validation_f1=0.0,
            decision_threshold=0.23
        )

        self.assertEqual(
            result["status"],
            "unavailable_reference"
        )

        self.assertFalse(
            result["trigger_eligible"]
        )

    def test_classification_invalid_inputs(self):
        cases = [
            ([0, 2], [0, 1], 0.6, 0.23),
            ([0, 1], [0], 0.6, 0.23),
            ([0, 1], [0, 1.1], 0.6, 0.23),
            ([0, 1], [0, 1], 1.1, 0.23),
            ([0, 1], [0, 1], 0.6, -0.1)
        ]

        for actual, scores, f1, threshold in cases:
            with self.subTest(
                f1=f1,
                threshold=threshold
            ):
                with self.assertRaises(ValueError):
                    assess_classification_drift(
                        "target_rain_next24h",
                        actual,
                        scores,
                        f1,
                        threshold
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)