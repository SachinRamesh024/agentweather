import argparse
import os
from datetime import datetime, timedelta, timezone

from src.database.storage import connect

LOOKBACK_HOURS = 24
MAX_PER_RUN = 2
RETRY_MINUTES = 15


def utc_now():
    return datetime.now(timezone.utc)


def pending_hours(db, now):
    cutoff = now - timedelta(hours=LOOKBACK_HOURS)
    query = {
        'observation_time': {'$gte': cutoff, '$lte': now},
        'input_history': {'$exists': True},
        'graph_state.status': 'success',
    }
    hours = []
    for row in db['forecasts'].find(query, {'_id': 1}).sort('observation_time', -1):
        hour = row['_id']
        if db['forecast_explanations'].find_one({'_id': hour}, {'_id': 1}):
            continue
        previous = db['xai_runs'].find_one({'_id': hour})
        if previous and previous.get('status') in ('running', 'failed'):
            if previous['updated_at'] > now - timedelta(minutes=RETRY_MINUTES):
                continue
        hours.append(hour)
        if len(hours) >= MAX_PER_RUN:
            break
    return hours


def run_pending(db, save=False, github_output=None):
    hours = pending_hours(db, utc_now())
    print('Pending explanation hours:', len(hours), flush=True)
    for hour in hours:
        print('  ', hour.isoformat(), flush=True)
    if not save:
        if github_output:
            with open(github_output, 'a', encoding='utf-8') as output:
                output.write(f"pending={'true' if hours else 'false'}\n")
        print('Selection preview only; no database writes or model inference')
        return 0
    if not hours:
        print('No eligible unexplained forecasts')
        return 0

    from src.explainability.explain_forecast import explain_forecast

    runs = db['xai_runs']
    failures = 0
    for hour in hours:
        runs.update_one({'_id': hour}, {
            '$set': {'observation_time': hour, 'status': 'running', 'updated_at': utc_now()},
            '$inc': {'attempts': 1},
            '$unset': {'error_type': '', 'finished_at': ''},
        }, upsert=True)
        try:
            forecast = db['forecasts'].find_one({'_id': hour})
            document, created = explain_forecast(db, forecast, save=True)
            runs.update_one({'_id': hour}, {'$set': {
                'status': 'success', 'updated_at': utc_now(), 'finished_at': utc_now(),
                'explanation_id': document['_id'], 'created': created,
                'duration_seconds': document['duration_seconds'],
            }})
            print('Explanation saved' if created else 'Existing explanation retained', hour, flush=True)
        except Exception as exc:
            failures += 1
            runs.update_one({'_id': hour}, {'$set': {
                'status': 'failed', 'updated_at': utc_now(), 'finished_at': utc_now(),
                'error_type': type(exc).__name__,
            }})
            print('Explanation failed:', hour, type(exc).__name__, flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--apply', action='store_true')
    parser.add_argument('--github-output', action='store_true')
    args = parser.parse_args()
    if args.github_output and not args.dry_run:
        parser.error('--github-output requires --dry-run')
    output = os.environ['GITHUB_OUTPUT'] if args.github_output else None
    client, db = connect()
    try:
        failures = run_pending(db, save=args.apply, github_output=output)
        if failures:
            raise SystemExit(f'{failures} explanation run(s) failed; see xai_runs')
    finally:
        client.close()


if __name__ == '__main__':
    main()
