from datetime import datetime, timezone
from uuid import uuid4

from pymongo.errors import DuplicateKeyError


LOCK_ID = "model_registry"


def acquire_registry_lock(db):
    owner = uuid4().hex

    try:
        db["registry_locks"].insert_one({
            "_id": LOCK_ID,
            "owner": owner,
            "acquired_at": datetime.now(timezone.utc)
        })

    except DuplicateKeyError as exc:
        raise RuntimeError(
            "Another registry operation holds the lock"
        ) from exc

    print("Registry write lock acquired")

    return owner


def release_registry_lock(db, owner):
    result = db["registry_locks"].delete_one({
        "_id": LOCK_ID,
        "owner": owner
    })

    if result.deleted_count != 1:
        raise RuntimeError(
            "Registry lock ownership mismatch"
        )

    print("Registry write lock released")