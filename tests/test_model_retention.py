from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from bson import ObjectId

from src.models.train import TARGETS, RAIN
from src.database.model_retention import cleanup


def make_document(target, version, age, recognized=True):
    return {
        "_id": version,
        "length": 1024,
        "metadata": {
            "target": target,
            "family": "Ridge",
            "created_at": (
                datetime.now(timezone.utc)
                - timedelta(hours=age)
            ),
            "details": {
                "run_id": "retention_test"
            } if recognized else {}
        }
    }


def main():
    registry = MagicMock()

    targets = list(TARGETS) + [RAIN]

    active = [
        {
            "_id": target,
            "version": ObjectId()
        }
        for target in targets
    ]

    target = targets[0]

    previous = ObjectId()
    obsolete = ObjectId()
    recent = ObjectId()
    unknown = ObjectId()
    missing_metadata = ObjectId()

    active[0]["previous_version"] = previous

    documents = [
        make_document(
            record["_id"],
            record["version"],
            age=100
        )
        for record in active
    ]

    documents.extend([
        make_document(target, previous, age=100),
        make_document(target, obsolete, age=100),
        make_document(target, recent, age=12),
        make_document("unknown_target", unknown, age=100),
        make_document(
            target,
            missing_metadata,
            age=100,
            recognized=False
        )
    ])

    registry.list_active.return_value = active
    registry.versions.find.return_value = documents
    registry.storage_usage.return_value = 106_820_000

    print("===== DRY RUN TEST =====")

    cleanup(registry, apply=False)

    registry.bucket.delete.assert_not_called()

    print("Dry run safety: passed")

    print("\n===== CLEANUP TEST =====")

    cleanup(registry, apply=True)

    registry.bucket.delete.assert_called_once_with(
        obsolete
    )

    registry.db[
        "model_cleanup_logs"
    ].insert_one.assert_called_once()

    print("Active model protection: passed")
    print("Previous version protection: passed")
    print("Recent artifact protection: passed")
    print("Unknown artifact protection: passed")
    print("Missing metadata protection: passed")
    print("Obsolete version deletion: passed")
    print("Cleanup logging: passed")

    registry.bucket.delete.reset_mock()

    registry.list_active.return_value = active[:-1]

    try:
        cleanup(registry, apply=True)

    except RuntimeError:
        print("Incomplete active set protection: passed")

    else:
        raise AssertionError(
            "Incomplete active set was not rejected"
        )

    registry.bucket.delete.assert_not_called()

    print("\nAll model retention tests passed")
    print("No real database records modified")


if __name__ == "__main__":
    main()