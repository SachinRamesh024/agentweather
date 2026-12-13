import math

import pandas as pd

PKT = 'Asia/Karachi'
METRICS = {
    'us_aqi': ('Air quality (US AQI)', '', 0),
    'temperature_2m': ('Temperature', '°C', 1),
    'relative_humidity_2m': ('Humidity', '%', 1),
    'wind_speed_10m': ('Wind speed', 'km/h', 1),
    'uv_index': ('UV index', '', 2),
    'precipitation': ('Precipitation', 'mm', 3),
}
TARGETS = {f'target_{key}_24h': value[0] for key, value in METRICS.items()}
TARGETS.update({'target_wind_dir_sin_24h': 'Wind direction (sine)',
                'target_wind_dir_cos_24h': 'Wind direction (cosine)',
                'target_rain_next24h': 'Rain occurrence score'})
RAIN = 'target_rain_next24h'
RAW_FIELDS = ['time', *METRICS, 'wind_direction_10m', 'surface_pressure',
              'pm2_5', 'pm10', 'carbon_monoxide', 'nitrogen_dioxide',
              'sulphur_dioxide', 'ozone']
FIELDS = {
    'raw_observations': RAW_FIELDS,
    'forecasts': ['observation_time', 'forecast_time', 'issued_at', 'summary',
                  'predictions', 'baseline_predictions', 'model_versions', 'graph_state',
                  'lead_time_hours', 'rain_window_start', 'rain_window_end', 'duration_seconds'],
    'alerts': ['forecast_id', 'observation_time', 'forecast_time', 'created_at', 'alert_triggered',
               'severity', 'hazard_count', 'hazards', 'messages', 'message_source', 'hazard_events',
               'duration_seconds'],
    'weather_reports': ['forecast_id', 'forecast_time', 'created_at', 'report_date', 'headline',
                        'body', 'message_source', 'severity', 'duration_seconds'],
    'agent_call_logs': ['agent', 'forecast_id', 'provider', 'model', 'latency_ms', 'status',
                        'http_status', 'created_at'],
    'drift_logs': ['observation_time', 'created_at', 'window_start', 'window_end', 'recent_feature_rows',
                   'imputed_feature_rows', 'data_status_counts', 'model_status_counts', 'mature_forecasts',
                   'data_results', 'model_results', 'decision', 'duration_seconds'],
    'pipeline_runs': ['hour', 'attempts', 'status', 'started_at', 'finished_at', 'duration_seconds'],
    'retraining_requests': ['assessment_id', 'created_at', 'status', 'decision', 'eligible_targets'],
    'forecast_explanations': ['forecast_id', 'observation_time', 'forecast_time', 'created_at',
                              'xai_version', 'model_versions', 'results', 'duration_seconds'],
    'xai_runs': ['observation_time', 'status', 'attempts', 'duration_seconds', 'finished_at', 'error_type'],
    'drift_notifications': ['observation_time', 'created_at', 'decision', 'drift_id'],
}
SORT = {'raw_observations': 'time', 'agent_call_logs': 'created_at', 'pipeline_runs': 'hour'}


def timestamp(value):
    if value is None:
        return None
    stamp = pd.to_datetime(value, utc=True, errors='coerce')
    return None if pd.isna(stamp) else stamp


def local_time(value):
    stamp = timestamp(value)
    return stamp.tz_convert(PKT).strftime('%d %b %Y, %H:%M') + ' PKT' if stamp is not None else 'Unavailable'


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def fmt(value, digits=2, unit=''):
    value = number(value)
    return '—' if value is None else f'{value:,.{digits}f}' + (f' {unit}' if unit else '')


def direction(value):
    value = number(value)
    if value is None:
        return 'Direction unavailable'
    names = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
    return f'{round(value) % 360}° {names[int((value + 22.5) // 45) % 8]}'


def aqi_category(value):
    value = number(value)
    if value is None:
        return 'Unavailable'
    for limit, label in [(50, 'Good'), (100, 'Moderate'), (150, 'Unhealthy for sensitive groups'),
                         (200, 'Unhealthy'), (300, 'Very unhealthy')]:
        if value <= limit:
            return label
    return 'Hazardous'


def freshness(observation, forecast=None, now=None):
    now = timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
    obs, target = timestamp(observation), timestamp(forecast)
    if obs is None:
        return 'Unavailable'
    if target is not None and target <= now:
        return 'Expired forecast'
    if obs > now:
        return 'Unexpected future observation'
    return 'Delayed' if now - obs > pd.Timedelta(hours=2) else 'Recent'


def recent(db, collection, limit=1, query=None):
    if collection not in FIELDS or not 1 <= limit <= 20000:
        raise ValueError('Invalid dashboard query')
    projection = {field: 1 for field in FIELDS[collection]}
    return list(db[collection].find(query or {}, projection)
                .sort(SORT.get(collection, '_id'), -1).limit(limit))


def active_metadata(db):
    records = list(db['active_models'].find({}, {'version': 1, 'family': 1, 'promoted_at': 1}).limit(20))
    versions = [row['version'] for row in records if 'version' in row]
    projection = {f'metadata.{field}': 1 for field in ['target', 'family', 'size_bytes', 'details']}
    artifacts = {str(row['_id']): row.get('metadata', {}) for row in
                 db['model_artifacts.files'].find({'_id': {'$in': versions}}, projection)}
    return [{**row, 'metadata': artifacts.get(str(row.get('version')), {})} for row in records]


def raw_frame(rows):
    frame = pd.DataFrame(rows).reindex(columns=RAW_FIELDS)
    if frame.empty:
        return frame
    frame['time'] = pd.to_datetime(frame['time'], utc=True, errors='coerce').dt.tz_convert(PKT)
    for col in RAW_FIELDS[1:]:
        frame[col] = pd.to_numeric(frame[col], errors='coerce').replace([float('inf'), -float('inf')], float('nan'))
    return frame.dropna(subset=['time']).sort_values('time').drop_duplicates('time', keep='last')


def hourly_frame(rows):
    frame = raw_frame(rows)
    if frame.empty:
        return frame
    return frame.set_index('time').asfreq('h').reset_index()


def matching_explanation(document, forecast):
    return (document.get('forecast_id') == forecast.get('_id') and
            document.get('model_versions') == forecast.get('model_versions') and
            document.get('forecast_time') == forecast.get('forecast_time'))


def recent_importance(documents, target, version, xai_version):
    totals, seen = {}, set()
    for doc in documents:
        result = doc.get('results', {}).get(target, {})
        if (doc.get('_id') in seen or doc.get('xai_version') != xai_version or
                result.get('model_version') != version):
            continue
        seen.add(doc.get('_id'))
        for row in result.get('contributions', []):
            value = number(row.get('shap_value'))
            if value is not None:
                group = row['group']
                totals[group] = totals.get(group, 0) + abs(value)
    return len(seen), sorted([{'Group': key, 'Mean |SHAP|': val / len(seen)}
                             for key, val in totals.items()], key=lambda row: row['Mean |SHAP|'], reverse=True)


def model_rows(records):
    regression, rain = [], []
    for row in sorted(records, key=lambda r: list(TARGETS).index(r['_id']) if r['_id'] in TARGETS else 99):
        target = row['_id']
        details = row.get('metadata', {}).get('details', {})
        val, test, baseline = [details.get(key) or {} for key in ('validation', 'test', 'baseline_validation')]
        base = {'Target': TARGETS.get(target, target), 'Model': row.get('family'),
                'Version': str(row.get('version')), 'Promoted (PKT)': local_time(row.get('promoted_at')),
                'Validation end (PKT)': local_time(details.get('validation_end'))}
        if target == RAIN:
            rain.append({**base, 'Baseline val F1': baseline.get('F1'), 'Val F1': val.get('F1'),
                         'Test F1': test.get('F1'), 'Test precision': test.get('Precision'),
                         'Test recall': test.get('Recall'), 'Test ROC-AUC': test.get('ROC_AUC'),
                         'Threshold': details.get('threshold')})
        else:
            regression.append({**base, 'Baseline val RMSE': baseline.get('RMSE'),
                               'Val RMSE': val.get('RMSE'), 'Val MAE': val.get('MAE'), 'Val R²': val.get('R2'),
                               'Test RMSE': test.get('RMSE'), 'Test MAE': test.get('MAE'), 'Test R²': test.get('R2')})
    return regression, rain
