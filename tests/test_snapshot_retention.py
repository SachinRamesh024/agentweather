import copy
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from src.explainability.snapshot_retention import cleanup_snapshots


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
        self.db = {name: MagicMock() for name in ('forecasts', 'forecast_explanations')}
        self.forecasts = self.db['forecasts']
        self.explanations = self.db['forecast_explanations']
        self.explanations.find_one.return_value = None
        self.forecasts.update_one.return_value.modified_count = 1

    def forecast(self, days):
        hour = self.now - timedelta(days=days)
        return {'_id': hour, 'observation_time': hour,
                'input_history': {'sha256': 'a'*64, 'version': 1,
                                  'timestamps': ['example'], 'features': ['x']},
                'predictions': {str(i): float(i) for i in range(9)},
                'model_versions': {str(i): {'version': str(i), 'family': 'Ridge'} for i in range(9)}}

    def explanation(self, forecast):
        return {'_id': forecast['_id'], 'forecast_id': forecast['_id'],
                'input_sha256': forecast['input_history']['sha256'],
                'model_versions': copy.deepcopy(forecast['model_versions']),
                'results': {target: {'prediction': value, 'model_version': target,
                                     'additivity_residual': 1e-10}
                            for target, value in forecast['predictions'].items()}}

    def rows(self, *rows):
        self.forecasts.find.return_value.sort.return_value = list(rows)

    def test_removed_snapshot_message(self):
        from src.explainability.snapshot import restore_history
        with self.assertRaisesRegex(ValueError, "removed by retention policy"):
            restore_history({"input_history_retention": {"reason": "explained"}})

    def test_empty(self):
        self.rows()
        result = cleanup_snapshots(self.db, apply=True, now=self.now)
        self.assertEqual(result['removed'], 0)
        self.forecasts.update_one.assert_not_called()
        query = self.forecasts.find.call_args.args[0]
        self.assertEqual(query['_id']['$lte'], self.now - timedelta(days=7))
        self.assertEqual(query['input_history'], {'$exists': True})

    def test_dry_run(self):
        self.rows(self.forecast(31))
        result = cleanup_snapshots(self.db, now=self.now)
        self.assertEqual(result['eligible'], 1)
        self.assertEqual(result['removed'], 0)
        self.forecasts.update_one.assert_not_called()

    def test_explained_boundary(self):
        row = self.forecast(7)
        self.rows(row)
        self.explanations.find_one.return_value = self.explanation(row)
        result = cleanup_snapshots(self.db, apply=True, now=self.now)
        self.assertEqual(result['explained'], 1)
        self.assertEqual(result['removed'], 1)
        query, update = self.forecasts.update_one.call_args.args
        self.assertEqual(query['input_history.sha256'], 'a'*64)
        self.assertEqual(update['$unset'], {'input_history': ''})
        self.assertEqual(set(update['$set']), {'input_history_retention'})
        self.assertEqual(update['$set']['input_history_retention']['sha256'], 'a'*64)
        self.assertEqual(update['$set']['input_history_retention']['reason'], 'explained')
        self.explanations.delete_one.assert_not_called()
        self.forecasts.delete_one.assert_not_called()

    def test_unexplained_recent(self):
        self.rows(self.forecast(29))
        result = cleanup_snapshots(self.db, apply=True, now=self.now)
        self.assertEqual(result['retained_recent'], 1)
        self.forecasts.update_one.assert_not_called()

    def test_unexplained_boundary(self):
        self.rows(self.forecast(30))
        result = cleanup_snapshots(self.db, apply=True, now=self.now)
        self.assertEqual(result['unexplained'], 1)
        self.assertEqual(result['removed'], 1)
        self.assertEqual(self.forecasts.update_one.call_args.args[1]['$set']['input_history_retention']['retention_days'], 30)

    def test_mismatched_explanation(self):
        row = self.forecast(40)
        self.rows(row)
        for field in ('input_sha256', 'model_versions', 'results'):
            with self.subTest(field=field):
                explanation = self.explanation(row)
                explanation[field] = None
                self.explanations.find_one.return_value = explanation
                result = cleanup_snapshots(self.db, apply=True, now=self.now)
                self.assertEqual(result['retained_mismatch'], 1)
        self.forecasts.update_one.assert_not_called()

    def test_prediction_mismatch(self):
        row = self.forecast(8)
        self.rows(row)
        explanation = self.explanation(row)
        explanation['results']['0']['prediction'] = 1.0
        self.explanations.find_one.return_value = explanation
        self.assertEqual(cleanup_snapshots(self.db, apply=True, now=self.now)['retained_mismatch'], 1)
        self.forecasts.update_one.assert_not_called()

    def test_invalid_snapshot(self):
        row = self.forecast(40)
        row['input_history'].pop('sha256')
        self.rows(row)
        self.assertEqual(cleanup_snapshots(self.db, apply=True, now=self.now)['retained_mismatch'], 1)
        self.forecasts.update_one.assert_not_called()

    def test_changed_snapshot(self):
        self.rows(self.forecast(30))
        self.forecasts.update_one.return_value.modified_count = 0
        result = cleanup_snapshots(self.db, apply=True, now=self.now)
        self.assertEqual(result['changed'], 1)
        self.assertEqual(result['removed'], 0)

    @patch('src.explainability.snapshot_retention.MAX_PER_RUN', 2)
    def test_limit(self):
        self.rows(*(self.forecast(i) for i in (33, 32, 31)))
        result = cleanup_snapshots(self.db, apply=True, now=self.now)
        self.assertEqual(result['removed'], 2)
        self.assertEqual(self.forecasts.update_one.call_count, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
