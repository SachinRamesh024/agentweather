import unittest
from dashboard.ui import aqi_style, current_cards, forecast_cards, advisory, report_card, agent_cards, stat_cards

class DashboardUITests(unittest.TestCase):
    def test_aqi_boundaries(self):
        self.assertEqual(aqi_style(50)[0], aqi_style(0)[0])
        self.assertNotEqual(aqi_style(50)[0], aqi_style(51)[0])
        self.assertEqual(aqi_style(900)[1], 100)
        self.assertIsNone(aqi_style(None)[1])

    def test_current_cards(self):
        markup = current_cards({'us_aqi':155,'temperature_2m':24.3,'wind_direction_10m':351})
        self.assertIn('155', markup)
        self.assertIn('Unhealthy', markup)
        self.assertIn('24.3 °C', markup)
        self.assertIn('351° N', markup)
        self.assertIn('—', markup)

    def test_forecast_cards(self):
        markup = forecast_cards({'us_aqi':138,'rain_predicted':False,'precipitation':.009})
        self.assertEqual(markup.count('class="aw-tile"'),6)
        self.assertIn('No rain predicted',markup)
        self.assertIn('0.009 mm',markup)

    def test_escape_untrusted_text(self):
        payload = '<script>alert(1)</script>'
        self.assertNotIn(payload, report_card({'headline':payload,'body':payload}))
        self.assertNotIn(payload, advisory({'alert_triggered':True,'hazards':[{'message':payload}]},{}))
        self.assertIn('&lt;script&gt;',report_card({'body':payload}))

    def test_delayed_advisory(self):
        markup=advisory({'alert_triggered':True,'severity':'advisory'}, {'observation_time':'2020-01-01T00:00Z','forecast_time':'2020-01-02T00:00Z'})
        self.assertIn('not a current warning',markup)

    def test_agent_states(self):
        markup=agent_cards({'forecast_status':'created','alert_status':'failed','drift_status':'reused','report_status':'skipped'})
        self.assertEqual(markup.count('class="aw-stat"'),4)
        self.assertIn('Not required for this run',markup)
        self.assertIn('Existing result reused',markup)
        self.assertIn('Failed',markup)

    def test_stat_cards_escape(self):
        payload='<script>alert(1)</script>'
        markup=stat_cards([(payload,payload,'unknown','chart',payload)])
        self.assertNotIn(payload,markup)
        self.assertIn('&lt;script&gt;',markup)

if __name__ == '__main__':
    unittest.main()
