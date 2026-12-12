import argparse
import math
from datetime import datetime, timedelta, timezone

EXPLAINED_DAYS = 7
UNEXPLAINED_DAYS = 30
MAX_PER_RUN = 100


def utc_now():
    return datetime.now(timezone.utc)


def explanation_matches(forecast, explanation):
    try:
        snapshot = forecast['input_history']
        predictions = forecast['predictions']
        versions = forecast['model_versions']
        results = explanation['results']
        return (
            explanation['_id'] == forecast['_id']
            and explanation['forecast_id'] == forecast['_id']
            and explanation['input_sha256'] == snapshot['sha256']
            and explanation['model_versions'] == versions
            and len(predictions) == 9
            and set(results) == set(predictions) == set(versions)
            and all(
                results[target]['model_version'] == versions[target]['version']
                and math.isclose(results[target]['prediction'], value,
                                 rel_tol=1e-6, abs_tol=1e-6)
                and math.isfinite(results[target]['additivity_residual'])
                and abs(results[target]['additivity_residual']) <= 1e-5
                for target, value in predictions.items()
            )
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def cleanup_snapshots(db, apply=False, now=None):
    now = utc_now() if now is None else now
    if now.utcoffset() is None:
        raise ValueError('Retention time must be timezone-aware')
    explained_cutoff = now - timedelta(days=EXPLAINED_DAYS)
    unexplained_cutoff = now - timedelta(days=UNEXPLAINED_DAYS)
    forecasts = db['forecasts']
    explanations = db['forecast_explanations']
    query = {'_id': {'$lte': explained_cutoff},
             'input_history': {'$exists': True}}
    projection = {'_id': 1, 'observation_time': 1, 'predictions': 1,
                  'model_versions': 1, 'input_history.sha256': 1,
                  'input_history.version': 1, 'input_history.timestamps': 1,
                  'input_history.features': 1}
    counts = {'eligible': 0, 'explained': 0, 'unexplained': 0,
              'removed': 0, 'retained_mismatch': 0, 'retained_recent': 0,
              'changed': 0}
    for forecast in forecasts.find(query, projection).sort('_id', 1):
        hour = forecast['_id']
        snapshot = forecast.get('input_history')
        snapshot = snapshot if isinstance(snapshot, dict) else {}
        checksum = snapshot.get('sha256')
        if (forecast.get('observation_time') != hour
                or not isinstance(checksum, str) or len(checksum) != 64
                or not isinstance(snapshot.get('timestamps'), list)
                or not isinstance(snapshot.get('features'), list)):
            counts['retained_mismatch'] += 1
            print('KEEP | Invalid snapshot metadata |', hour)
            continue
        explanation = explanations.find_one({'_id': hour})
        if explanation is not None:
            if not explanation_matches(forecast, explanation):
                counts['retained_mismatch'] += 1
                print('KEEP | Explanation mismatch |', hour)
                continue
            reason = 'explained'
        elif hour <= unexplained_cutoff:
            reason = 'unexplained'
        else:
            counts['retained_recent'] += 1
            continue
        counts['eligible'] += 1
        counts[reason] += 1
        print('ELIGIBLE |', reason, '|', hour)
        if apply:
            # Preserve traceability and remove only the history field in one update.
            result = forecasts.update_one(
                {'_id': hour, 'input_history.sha256': checksum,
                 'input_history.values': {'$exists': True}},
                {'$set': {'input_history_retention': {
                    'sha256': checksum, 'version': snapshot.get('version'),
                    'rows': len(snapshot.get('timestamps', [])),
                    'features': len(snapshot.get('features', [])),
                    'removed_at': now, 'reason': reason,
                    'retention_days': EXPLAINED_DAYS if reason == 'explained' else UNEXPLAINED_DAYS,
                }}, '$unset': {'input_history': ''}}
            )
            if result.modified_count == 1:
                counts['removed'] += 1
            else:
                counts['changed'] += 1
        if counts['eligible'] >= MAX_PER_RUN:
            break
    print('\n===== SNAPSHOT RETENTION =====')
    for name, value in counts.items():
        print(f'{name}: {value}')
    print('Apply completed' if apply else 'Dry run completed; no database writes')
    return counts


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    from src.database.storage import connect
    client, db = connect()
    try:
        cleanup_snapshots(db, apply=args.apply)
    finally:
        client.close()


if __name__ == '__main__':
    main()
