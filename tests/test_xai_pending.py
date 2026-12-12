import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from src.explainability.run_pending import pending_hours, run_pending


class PendingTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 12, 9, tzinfo=timezone.utc)
        self.hours = [self.now - timedelta(hours=i) for i in range(1, 5)]
        self.db = {name: MagicMock() for name in ('forecasts', 'forecast_explanations', 'xai_runs')}
        self.db['forecasts'].find.return_value.sort.return_value = [{'_id': h} for h in self.hours]
        self.db['forecast_explanations'].find_one.return_value = None
        self.db['xai_runs'].find_one.return_value = None

    def test_limit_and_query(self):
        self.assertEqual(pending_hours(self.db, self.now), self.hours[:2])
        query = self.db['forecasts'].find.call_args.args[0]
        self.assertEqual(query['graph_state.status'], 'success')
        self.assertEqual(query['input_history'], {'$exists': True})
        self.assertEqual(query['observation_time']['$gte'], self.now - timedelta(hours=24))

    def test_skip_existing(self):
        self.db['forecast_explanations'].find_one.side_effect = lambda q, p: {'_id': q['_id']} if q['_id'] == self.hours[0] else None
        self.assertEqual(pending_hours(self.db, self.now), self.hours[1:3])

    def test_retry_delay(self):
        self.db['xai_runs'].find_one.side_effect = lambda q: {'status': 'failed', 'updated_at': self.now - timedelta(minutes=5)} if q['_id'] == self.hours[0] else None
        self.assertEqual(pending_hours(self.db, self.now), self.hours[1:3])

    def test_retry_old_failure(self):
        self.db['xai_runs'].find_one.return_value = {'status': 'failed', 'updated_at': self.now - timedelta(minutes=16)}
        self.assertEqual(pending_hours(self.db, self.now), self.hours[:2])

    def test_dry_run_no_writes(self):
        self.assertEqual(run_pending(self.db, save=False), 0)
        self.db['xai_runs'].update_one.assert_not_called()
        self.db['forecast_explanations'].insert_one.assert_not_called()

    def test_empty_apply(self):
        self.db['forecasts'].find.return_value.sort.return_value = []
        self.assertEqual(run_pending(self.db, save=True), 0)
        self.db['xai_runs'].update_one.assert_not_called()

    @patch('src.explainability.explain_forecast.explain_forecast')
    def test_success_and_failure(self, explain):
        self.db['forecasts'].find_one.side_effect = lambda q: {'_id': q['_id']}
        explain.side_effect = [RuntimeError('test failure'), ({'_id': self.hours[1], 'duration_seconds': 1.0}, True)]
        self.assertEqual(run_pending(self.db, save=True), 1)
        statuses = [c.args[1]['$set']['status'] for c in self.db['xai_runs'].update_one.call_args_list]
        self.assertEqual(statuses, ['running', 'failed', 'running', 'success'])
        self.assertEqual(explain.call_count, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
