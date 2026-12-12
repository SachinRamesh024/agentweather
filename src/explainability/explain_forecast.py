import argparse
from datetime import datetime, timezone
from time import perf_counter

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from src.database.storage import connect
from src.database.registry import ModelRegistry
from src.models.model_io import unpack_model
from src.models.train import TARGETS, RAIN
from src.explainability.snapshot import restore_history
from src.explainability.shap_engine import explain_target

XAI_VERSION = '1.0'


def explain_forecast(db, forecast, save=False):
    if forecast is None:
        raise ValueError("No forecast available")
    hour = forecast['_id']
    if hour != forecast['observation_time']:
        raise ValueError("Forecast identifier mismatch")
    collection = db['forecast_explanations']
    if save:
        existing = collection.find_one({'_id': hour})
        if existing is not None:
            if existing['model_versions'] != forecast['model_versions']:
                raise ValueError("Stored explanation model mismatch")
            return existing, False
    started = perf_counter()
    history = restore_history(forecast)
    expected = set(TARGETS) | {RAIN}
    if set(forecast['predictions']) != expected or set(forecast['model_versions']) != expected:
        raise ValueError("Incomplete forecast targets")
    registry = ModelRegistry(db)
    results = {}
    for target in list(TARGETS) + [RAIN]:
        spec = forecast['model_versions'][target]
        payload, metadata = registry.load(ObjectId(spec['version']))
        artifact = unpack_model(payload)
        if (artifact['target'] != target or metadata['target'] != target
                or artifact['family'] != spec['family'] or metadata['family'] != spec['family']):
            raise ValueError("Forecast model artifact mismatch")
        if artifact['family'] == 'LSTM':
            import torch
            torch.set_num_threads(4)
        result = explain_target(artifact, history, forecast['predictions'][target])
        result['model_version'] = spec['version']
        results[target] = result
        top = result['contributions'][0]
        print(f"{target} | {spec['family']} | base={result['base_value']:.5f} | "
              f"prediction={result['prediction']:.5f} | top={top['group']} "
              f"({top['shap_value']:+.5f}) | residual={result['additivity_residual']:.2e}", flush=True)
    document = {'_id': hour, 'forecast_id': hour, 'observation_time': hour,
                'forecast_time': forecast['forecast_time'], 'forecast_issued_at': forecast['issued_at'],
                'created_at': datetime.now(timezone.utc), 'xai_version': XAI_VERSION,
                'reference_policy': 'earlier_windows_in_captured_96h_history',
                'input_sha256': forecast['input_history']['sha256'],
                'model_versions': forecast['model_versions'], 'results': results,
                'duration_seconds': round(perf_counter()-started, 3)}
    if not save:
        return document, False
    try:
        collection.insert_one(document)
        return document, True
    except DuplicateKeyError:
        existing = collection.find_one({'_id': hour})
        if existing is None or existing['model_versions'] != forecast['model_versions']:
            raise
        return existing, False


def aggregate_importance(documents, target, model_version):
    totals = {}
    count = 0
    seen = set()
    for document in documents:
        if document['_id'] in seen:
            continue
        result = document.get('results', {}).get(target)
        if not result or result['model_version'] != model_version or document['xai_version'] != XAI_VERSION:
            continue
        seen.add(document['_id'])
        count += 1
        for row in result['contributions']:
            group = row['group']
            totals[group] = totals.get(group, 0.0) + abs(row['shap_value'])
    return {'target': target, 'model_version': model_version, 'sample_count': count,
            'importance': sorted([{'group': group, 'mean_abs_shap': value/count}
                                  for group, value in totals.items()],
                                 key=lambda row: row['mean_abs_shap'], reverse=True)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview-new', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--apply', action='store_true')
    parser.add_argument('--hour', help='Exact UTC observation hour (ISO 8601)')
    args = parser.parse_args()
    client, db = connect()
    try:
        if args.hour:
            hour = datetime.fromisoformat(args.hour.replace('Z', '+00:00'))
            if hour.utcoffset() is None or hour != hour.replace(minute=0, second=0, microsecond=0):
                raise ValueError("Hour must be timezone-aware and hourly")
            forecast = db['forecasts'].find_one({'_id': hour})
        else:
            forecast = db['forecasts'].find_one({}, sort=[('observation_time', -1)])
        if forecast is None:
            raise ValueError("No matching forecast")
        if args.preview_new:
            from src.agents.forecast_agent import generate_forecast
            forecast, _ = generate_forecast(db, save=False, observation_time=forecast['observation_time'])
            print("Preview only: newly computed forecast, not the historical issued forecast")
        document, created = explain_forecast(db, forecast, save=args.apply)
        print("\n===== EXPLANATION SUMMARY =====")
        print("Observation time:", document['observation_time'])
        print("Explained targets:", len(document['results']))
        print("Maximum absolute additivity residual:", max(abs(r['additivity_residual']) for r in document['results'].values()))
        print("Duration:", document['duration_seconds'], "seconds")
        print("Saved" if created else "Existing explanation retained" if args.apply else "Read-only preview; no database records written")
    finally:
        client.close()


if __name__ == '__main__':
    main()
