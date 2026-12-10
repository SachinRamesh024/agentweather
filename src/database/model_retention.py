import argparse
from datetime import datetime, timedelta, timezone

from src.database.storage import connect
from src.database.registry import ModelRegistry
from src.models.train import TARGETS, RAIN

from src.database.registry_lock import (
    acquire_registry_lock,
    release_registry_lock
)


GRACE_HOURS = 48


def protected_versions(registry):
    protected = set()

    for record in registry.list_active():
        protected.add(record["version"])

        previous = record.get("previous_version")

        if previous is not None:
            protected.add(previous)

    return protected


def cleanup(registry, apply=False):
    expected = set(TARGETS) | {RAIN}

    active = registry.list_active()

    active_targets = {
        record["_id"] for record in active
    }

    if active_targets != expected:
        raise RuntimeError(
            "Active model set is incomplete"
        )

    protected = protected_versions(registry)

    cutoff = datetime.now(
        timezone.utc
    ) - timedelta(hours=GRACE_HOURS)

    candidates = []

    print("===== MODEL RETENTION =====")

    for document in registry.versions.find():
        version = document["_id"]
        metadata = document.get("metadata", {})

        target = metadata.get("target")
        family = metadata.get("family")
        created = metadata.get("created_at")

        details = metadata.get("details", {})

        if target not in expected:
            print(f"KEEP | Unrecognized target | {version}")
            continue

        if version in protected:
            print(f"KEEP | Protected version | {target}")
            continue

        if not details.get("run_id") or created is None:
            print(f"KEEP | Unrecognized metadata | {target}")
            continue

        if created.tzinfo is None:
            created = created.replace(
                tzinfo=timezone.utc
            )

        if created >= cutoff:
            print(f"KEEP | Recent artifact | {target}")
            continue

        candidates.append({
            "version": version,
            "target": target,
            "family": family,
            "size_bytes": document["length"]
        })

        print(f"ELIGIBLE | {target} | {version}")

    before = registry.storage_usage()

    total_bytes = sum(
        item["size_bytes"]
        for item in candidates
    )

    print("\n===== RETENTION SUMMARY =====")
    print("Active models:", len(active))
    print("Protected versions:", len(protected))
    print("Eligible for deletion:", len(candidates))
    print(f"Current usage: {before / 1e6:.2f} MB")
    print(f"Potential recovery: {total_bytes / 1e6:.2f} MB")

    if not apply:
        print("\nDry run completed successfully")
        print("No artifacts deleted")
        return

    deleted = 0

    for item in candidates:
        version = item["version"]

        if version in protected_versions(registry):
            print(f"Skipping protected version: {version}")
            continue

        registry.bucket.delete(version)

        deleted += 1

        registry.db["model_cleanup_logs"].insert_one({
            **item,
            "deleted_at": datetime.now(timezone.utc)
        })

        print(f"Deleted: {version}")

    after = registry.storage_usage()

    print("\nDeleted artifacts:", deleted)
    print(f"Storage before: {before / 1e6:.2f} MB")
    print(f"Storage after: {after / 1e6:.2f} MB")
    print("Model retention completed successfully")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true"
    )

    args = parser.parse_args()

    client, db = connect()
    lock_owner = None

    try:
        if args.apply:
            lock_owner = acquire_registry_lock(db)

        registry = ModelRegistry(db)

        cleanup(
            registry,
            apply=args.apply
        )

    finally:
        try:
            if lock_owner is not None:
                release_registry_lock(db, lock_owner)

        finally:
            client.close()


if __name__ == "__main__":
    main()