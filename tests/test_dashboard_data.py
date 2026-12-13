import unittest
from unittest.mock import MagicMock

from dashboard.data import (fmt, direction, freshness, aqi_category, local_time,
                            hourly_frame, recent, recent_importance, model_rows,
                            matching_explanation, active_metadata)


class DashboardDataTests(unittest.TestCase):
    def test_missing_values(self):
        self.assertEqual(fmt(None), '—')
        self.assertEqual(fmt(float('nan')), '—')
        self.assertEqual(fmt(float('inf')), '—')
        self.assertEqual(fmt(0, 3, 'mm'), '0.000 mm')

    def test_direction_and_aqi(self):
        self.assertEqual(direction(315), '315° NW')
        self.assertEqual(direction(None), 'Direction unavailable')
        self.assertEqual(aqi_category(101), 'Unhealthy for sensitive groups')
        self.assertEqual(aqi_category(201), 'Very unhealthy')

    def test_local_time_and_staleness(self):
        now = '2026-12-12T14:00:00Z'
        self.assertEqual(local_time(now), '12 Dec 2026, 19:00 PKT')
        self.assertEqual(freshness('2026-12-12T13:00Z', now=now), 'Recent')
        self.assertEqual(freshness('2026-12-12T10:00Z', now=now), 'Delayed')
        self.assertEqual(freshness('2026-12-11T13:00Z', '2026-12-12T13:00Z', now), 'Expired forecast')

    def test_gaps_not_filled(self):
        frame = hourly_frame([{'time':'2026-12-12T00:00Z','us_aqi':100},
                              {'time':'2026-12-12T02:00Z','us_aqi':120}])
        self.assertEqual(len(frame), 3)
        self.assertTrue(frame.us_aqi.isna().iloc[1])
        self.assertEqual(frame.us_aqi.iloc[-1], 120)

    def test_projection_does_not_read_sensitive_fields(self):
        db = MagicMock()
        recent(db, 'agent_call_logs', 10)
        query, projection = db['agent_call_logs'].find.call_args.args
        for field in ['prompt', 'response', 'system_prompt', 'error']:
            self.assertNotIn(field, projection)
        recent(db, 'forecasts', 2)
        projection = db['forecasts'].find.call_args.args[1]
        self.assertNotIn('input_history', projection)
        self.assertNotIn('input_features', projection)
        with self.assertRaises(ValueError):
            recent(db, 'model_artifacts.chunks', 10)

    def test_active_metadata_joins_version(self):
        db = {'active_models': MagicMock(), 'model_artifacts.files': MagicMock()}
        db['active_models'].find.return_value.limit.return_value = [{'_id':'target_us_aqi_24h','version':'v1','family':'Ridge'}]
        db['model_artifacts.files'].find.return_value = [{'_id':'v1','metadata':{'target':'target_us_aqi_24h'}}]
        self.assertEqual(active_metadata(db)[0]['metadata']['target'], 'target_us_aqi_24h')
        self.assertEqual(db['model_artifacts.files'].find.call_args.args[0], {'_id':{'$in':['v1']}})

    def test_importance_same_version_only(self):
        target = 'target_us_aqi_24h'
        def doc(hour, version, value, xai='1.0'):
            return {'_id':hour,'xai_version':xai,'results':{target:{'model_version':version,'contributions':[{'group':'Wind','shap_value':value}]}}}
        a = doc(1,'v1',-2)
        count, rows = recent_importance([a,a,doc(2,'v1',4),doc(3,'v2',100),doc(4,'v1',100,'2.0')],target,'v1','1.0')
        self.assertEqual(count,2)
        self.assertEqual(rows,[{'Group':'Wind','Mean |SHAP|':3.0}])

    def test_explanation_matches_forecast(self):
        forecast = {'_id':1,'forecast_time':2,'model_versions':{'a':{'version':'v1'}}}
        explanation = {'forecast_id':1,'forecast_time':2,'model_versions':forecast['model_versions']}
        self.assertTrue(matching_explanation(explanation,forecast))
        self.assertFalse(matching_explanation({**explanation,'forecast_id':3},forecast))

    def test_model_metrics(self):
        rows = [{'_id':'target_us_aqi_24h','family':'RandomForest','version':'v1','metadata':{'details':{'validation':{'RMSE':8,'R2':.4},'test':{'RMSE':12},'baseline_validation':{'RMSE':9}}}},
                {'_id':'target_rain_next24h','family':'LSTM','version':'v2','metadata':{'details':{'validation':{'F1':.56},'test':{'F1':.51},'threshold':.23}}}]
        regression, rain = model_rows(rows)
        self.assertEqual(regression[0]['Baseline val RMSE'],9)
        self.assertEqual(regression[0]['Test RMSE'],12)
        self.assertEqual(rain[0]['Val F1'],.56)
        self.assertEqual(rain[0]['Threshold'],.23)


if __name__ == '__main__':
    unittest.main(verbosity=2)
