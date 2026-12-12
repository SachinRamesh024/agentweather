import copy
import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.explainability.snapshot import capture_history, restore_history
from src.explainability.shap_engine import (feature_groups, reference_inputs,
                                            exact_group_shap, explain_target)
from src.models.model_io import predict_artifact
from src.models.train import TARGETS, RAIN

TEMP = 'target_temperature_2m_24h'
PRECIP = 'target_precipitation_24h'


def sample_history():
    rng = np.random.default_rng(42)
    index = pd.date_range('2026-01-01', periods=96, freq='h', tz='UTC')
    return pd.DataFrame({'temperature_2m': rng.uniform(15, 35, 96),
                         'us_aqi': rng.uniform(40, 120, 96),
                         'rain_last24h': rng.integers(0, 2, 96).astype(float),
                         'precipitation': rng.uniform(0, 1, 96)}, index=index)


def sample_forecast():
    history = sample_history()
    return history, {'observation_time': history.index[-1],
                     'input_features': history.iloc[-1].to_dict(),
                     'input_history': capture_history(history, history.columns, history.index[-1])}


class ExplainabilityTests(unittest.TestCase):
    def test_snapshot_round_trip(self):
        history, forecast = sample_forecast()
        pd.testing.assert_frame_equal(restore_history(forecast), history, check_freq=False)

    def test_snapshot_missing(self):
        _, forecast = sample_forecast()
        del forecast['input_history']
        with self.assertRaises(ValueError):
            restore_history(forecast)

    def test_snapshot_corrupt(self):
        _, forecast = sample_forecast()
        forecast['input_history']['sha256'] = 'bad'
        with self.assertRaises(ValueError):
            restore_history(forecast)

    def test_snapshot_current_mismatch(self):
        _, forecast = sample_forecast()
        forecast['input_features']['us_aqi'] += 1
        with self.assertRaises(ValueError):
            restore_history(forecast)

    def test_reference_sequences(self):
        history = sample_history()
        actual, background, ends = reference_inputs(history, list(history.columns), 24)
        self.assertEqual(actual.shape, (24, 4))
        self.assertEqual(background.shape, (3, 24, 4))
        self.assertTrue(all(t < history.index[-24] for t in ends))
        np.testing.assert_array_equal(actual, history.iloc[-24:].to_numpy())

    def test_missing_sequence_rejected(self):
        history = sample_history().drop(sample_history().index[-2])
        with self.assertRaises(ValueError):
            reference_inputs(history, list(history.columns), 24)

    def test_group_schema(self):
        from src.features.engineering import RAW_COLUMNS, build_features
        history = sample_history()
        raw = pd.DataFrame(10.0, index=history.index, columns=RAW_COLUMNS)
        features = build_features(raw, with_targets=False).drop(columns='was_imputed').columns
        groups = feature_groups(features)
        self.assertEqual(len(features), 78)
        self.assertEqual(len(groups), 7)
        self.assertEqual(sorted(i for group in groups.values() for i in group), list(range(78)))
        with self.assertRaises(ValueError):
            feature_groups(['unknown_feature'])

    def test_full_feature_schema_explanation(self):
        from src.features.engineering import RAW_COLUMNS, build_features
        rng = np.random.default_rng(42)
        index = pd.date_range('2026-01-01', periods=200, freq='h', tz='UTC')
        raw = pd.DataFrame(rng.uniform(10, 30, (200, len(RAW_COLUMNS))), index=index, columns=RAW_COLUMNS)
        history = build_features(raw, with_targets=False).drop(columns='was_imputed').tail(96)
        history.index = history.index.tz_localize('UTC')
        model = Ridge().fit(history, history['temperature_2m'])
        artifact = {'target': TEMP, 'family': 'Ridge', 'features': list(history.columns), 'model': model}
        prediction = float(predict_artifact(artifact, history, [history.index[-1]])[0])
        result = explain_target(artifact, history, prediction)
        self.assertEqual(len(result['contributions']), 7)
        self.assertLess(abs(result['additivity_residual']), 1e-6)

    def test_exact_shap_interaction(self):
        actual = np.array([[2., 3.]])
        background = np.zeros((2, 1, 2))
        groups = {'a': [0], 'b': [1]}
        base, values = exact_group_shap(lambda x: x[:, 0, 0]*x[:, 0, 1], actual, background, groups)
        self.assertAlmostEqual(base, 0)
        np.testing.assert_allclose(values, [3, 3], atol=1e-8)

    def check_artifact(self, artifact):
        history = sample_history()
        prediction = float(predict_artifact(artifact, history, [history.index[-1]])[0])
        result = explain_target(artifact, history, prediction)
        self.assertAlmostEqual(result['base_value'] + sum(r['shap_value'] for r in result['contributions']), prediction, places=5)
        self.assertEqual(result['prediction'], prediction)
        return result

    def test_naive(self):
        result = self.check_artifact({'target': TEMP, 'family': 'naive_24h', 'features': []})
        self.assertEqual(len(result['contributions']), 1)

    def test_ridge(self):
        history = sample_history()
        model = make_pipeline(StandardScaler(), Ridge()).fit(history, history['temperature_2m'])
        self.check_artifact({'target': TEMP, 'family': 'Ridge', 'features': list(history.columns), 'model': model})

    def test_random_forest(self):
        history = sample_history()
        model = RandomForestRegressor(n_estimators=5, random_state=42).fit(history, history['temperature_2m'])
        self.check_artifact({'target': TEMP, 'family': 'RandomForest', 'features': list(history.columns), 'model': model})

    def test_rain_probability(self):
        history = sample_history()
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(history, history['rain_last24h'])
        result = self.check_artifact({'target': RAIN, 'family': 'LogisticRegression', 'features': list(history.columns), 'model': model})
        self.assertEqual(result['output_space'], 'rain_score')

    def test_random_forest_rain(self):
        history = sample_history()
        model = RandomForestClassifier(n_estimators=5, random_state=42).fit(history, history['rain_last24h'])
        self.check_artifact({'target': RAIN, 'family': 'RandomForest', 'features': list(history.columns), 'model': model})

    def test_clipped_regression(self):
        history = sample_history()
        model = Ridge().fit(history, -history['precipitation'] - 1)
        result = self.check_artifact({'target': PRECIP, 'family': 'Ridge', 'features': list(history.columns), 'model': model})
        self.assertEqual(result['prediction'], 0)
        self.assertEqual(result['base_value'], 0)
        self.assertTrue(all(row['shap_value'] == 0 for row in result['contributions']))

    def test_mismatched_prediction(self):
        history = sample_history()
        with self.assertRaisesRegex(ValueError, 'cannot be reproduced'):
            explain_target({'target': TEMP, 'family': 'naive_24h', 'features': []}, history, -999)

    def test_lstm_regression_and_rain(self):
        import torch
        from src.models.deep_learning import WeatherLSTM
        torch.manual_seed(42)
        torch.set_num_threads(2)
        history = sample_history()
        model = WeatherLSTM(len(history.columns), hidden_size=4, layers=1)
        y = np.tile(history['temperature_2m'].to_numpy()[:, None], (1, len(TARGETS)))
        artifact = {'family': 'LSTM', 'features': list(history.columns), 'model': model,
                    'lookback': 24, 'x_scaler': StandardScaler().fit(history),
                    'y_scaler': StandardScaler().fit(y), 'regression_targets': list(TARGETS)}
        for target in (PRECIP, RAIN):
            with self.subTest(target=target):
                result = self.check_artifact({**artifact, 'target': target})
                self.assertEqual(result['lookback_hours'], 24)
                self.assertEqual(result['reference_count'], 3)

    @unittest.skipUnless(find_spec('prophet'), 'Prophet unavailable in test environment')
    def test_prophet(self):
        from src.models.statistical import fit_model
        history = sample_history()
        history[TEMP] = history['temperature_2m'] + 1
        model = fit_model(history, TEMP, 'temperature_2m')
        self.check_artifact({'target': TEMP, 'family': 'Prophet', 'features': [], 'model': model})


if __name__ == '__main__':
    unittest.main(verbosity=2)
