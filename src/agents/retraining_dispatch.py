import argparse
import os
from datetime import datetime, timedelta, timezone
from pprint import pprint

import requests
from pymongo.errors import DuplicateKeyError


REPOSITORY = "SachinRamesh024/agentweather"
WORKFLOW = "retraining.yml"
BRANCH = "main"
COOLDOWN = timedelta(hours=24)
WORKFLOW_COOLDOWN = timedelta(hours=6)
MAX_ASSESSMENT_AGE = timedelta(hours=2)
API = f"https://api.github.com/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}"
REQUESTS = "retraining_requests"
CONTROL = "retraining_dispatch_control"


def utc_now():
    return datetime.now(timezone.utc)


def github_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }


def workflow_status(token, now):
    response = requests.get(
        f"{API}/runs", headers=github_headers(token),
        params={"per_page": 100}, timeout=(5, 20)
    )
    response.raise_for_status()
    runs = response.json()["workflow_runs"]

    if any(run["status"] != "completed" for run in runs):
        return "workflow_active"

    for run in runs:
        if run["head_branch"] != BRANCH:
            continue
        created = datetime.fromisoformat(
            run["created_at"].replace("Z", "+00:00")
        )
        if created > now - WORKFLOW_COOLDOWN:
            return "workflow_cooldown"

    return "ready"


def request_workflow(token):
    response = requests.post(
        f"{API}/dispatches", headers=github_headers(token),
        json={"ref": BRANCH, "inputs": {"apply": "true"}},
        timeout=(5, 20)
    )
    response.raise_for_status()
    if response.status_code not in (200, 204):
        raise ValueError("Unexpected dispatch response")
    return response.status_code


def active_cutoffs(db, assessment):
    active = list(db["active_models"].find({}))
    versions = {record["_id"]: str(record["version"]) for record in active}
    if not versions or versions != assessment["model_versions"]:
        return None

    cutoffs = {}
    for record in active:
        artifact = db["model_artifacts.files"].find_one({"_id": record["version"]})
        if artifact is None:
            raise RuntimeError("Active model artifact missing")
        metadata = artifact["metadata"]
        if metadata["target"] != record["_id"]:
            raise ValueError("Active model target mismatch")
        cutoff = datetime.fromisoformat(metadata["details"]["dataset"]["data_end"])
        if cutoff.utcoffset() is None:
            raise ValueError("Training cutoff must be timezone-aware")
        cutoffs[record["_id"]] = cutoff
    return cutoffs


def relevant_targets(assessment, cutoffs):
    decision = assessment["decision"]
    if decision["persistent_data_drift"]:
        return sorted(cutoffs)
    targets = sorted({item["metric"] for item in decision["persistent_model_drift"]})
    if not targets or not set(targets) <= set(cutoffs):
        raise ValueError("Invalid persistent drift targets")
    return targets


def fresh_readiness(db, assessment, cutoffs):
    from src.pipelines.publish_models import MIN_FRESH_ROWS, fresh_promotion_timestamps

    as_of = assessment["observation_time"]
    targets = relevant_targets(assessment, cutoffs)
    last_mature = as_of - timedelta(hours=24)
    upper_bounds = {
        target: max(0, int((last_mature - cutoffs[target]).total_seconds() // 3600))
        for target in targets
    }
    possible = [target for target in targets if upper_bounds[target] >= MIN_FRESH_ROWS]
    result = {
        "fresh_row_upper_bounds": upper_bounds,
        "fresh_rows_checked": {},
        "eligible_targets": []
    }
    if not possible:
        return result

    from src.models.training_data import prepare_training_data
    from src.pipelines.training_pipeline import eligible_rows

    data = prepare_training_data(db)
    raw = data["raw"]
    test = eligible_rows(raw, data["test"], data["features"]).index
    test = test[test <= last_mature]
    for target in possible:
        cutoff = cutoffs[target]
        result["fresh_rows_checked"][target] = int((test > cutoff).sum())
        fresh = fresh_promotion_timestamps(raw, test, cutoff, target)
        if fresh is not None:
            result["eligible_targets"].append(target)
    return result


def evaluate_readiness(db, assessment, token, now):
    if not assessment["decision"]["retraining_recommended"]:
        return {"status": "not_recommended"}

    as_of = assessment["observation_time"]
    if not timedelta(0) <= now - as_of <= MAX_ASSESSMENT_AGE:
        return {"status": "stale_assessment"}

    cutoffs = active_cutoffs(db, assessment)
    if cutoffs is None:
        return {"status": "active_models_changed"}

    fresh = fresh_readiness(db, assessment, cutoffs)
    if not fresh["eligible_targets"]:
        return {"status": "insufficient_fresh_data", **fresh}

    control = db[CONTROL].find_one({"_id": "global"})
    if control and control["last_attempt_at"] > now - COOLDOWN:
        return {"status": "dispatch_cooldown", **fresh}

    if not token:
        return {"status": "missing_token", **fresh}

    try:
        status = workflow_status(token, now)
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        return {"status": "workflow_check_failed", "error": type(error).__name__, **fresh}

    return {"status": status, **fresh}


def claim_dispatch(db, as_of, now):
    try:
        result = db[CONTROL].update_one(
            {
                "_id": "global",
                "$or": [
                    {"last_attempt_at": {"$lte": now - COOLDOWN}},
                    {"last_attempt_at": {"$exists": False}}
                ]
            },
            {"$set": {"last_attempt_at": now, "assessment_id": as_of}},
            upsert=True
        )
        return bool(result.matched_count or result.upserted_id is not None)
    except DuplicateKeyError:
        return False


def handle_retraining(db, assessment, save=False, token=None, now=None):
    now = utc_now() if now is None else now
    token = (os.getenv("GITHUB_TOKEN", "") if token is None else token).strip()
    as_of = assessment["observation_time"]
    if assessment["_id"] != as_of:
        raise ValueError("Drift assessment ID mismatch")
    collection = db[REQUESTS]

    if save:
        existing = collection.find_one({"_id": as_of})
        if existing is not None:
            return existing

    readiness = evaluate_readiness(db, assessment, token, now)
    document = {
        "_id": as_of,
        "assessment_id": as_of,
        "created_at": now,
        "decision": assessment["decision"],
        "model_versions": assessment["model_versions"],
        "workflow": WORKFLOW,
        **readiness
    }
    if not save:
        return document

    if document["status"] == "ready":
        document["status"] = "pending_dispatch"

    try:
        collection.insert_one(document)
    except DuplicateKeyError:
        existing = collection.find_one({"_id": as_of})
        if existing is None:
            raise
        return existing

    if document["status"] != "pending_dispatch":
        return document

    if not claim_dispatch(db, as_of, now):
        update = {"status": "dispatch_cooldown"}
    else:
        try:
            http_status = request_workflow(token)
            update = {"status": "dispatched", "http_status": http_status}
        except (requests.RequestException, ValueError) as error:
            update = {"status": "dispatch_unconfirmed", "error": type(error).__name__}

    update["updated_at"] = utc_now()
    collection.update_one({"_id": as_of}, {"$set": update})
    document.update(update)
    return document


def main():
    from src.database.storage import connect

    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    client, db = connect()
    try:
        assessment = db["drift_logs"].find_one({}, sort=[("observation_time", -1)])
        if assessment is None:
            raise RuntimeError("No drift assessment available")
        document = handle_retraining(db, assessment, save=args.apply)
        pprint(document)
        if not args.apply:
            print("Dry run: no request saved and no workflow dispatched")
    finally:
        client.close()


if __name__ == "__main__":
    main()
