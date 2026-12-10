from src.database.storage import connect

from src.database.registry_lock import (
    acquire_registry_lock,
    release_registry_lock,
    LOCK_ID
)


def main():
    client, db = connect()

    owner = None

    try:
        owner = acquire_registry_lock(db)

        print("Initial lock acquisition: passed")

        try:
            acquire_registry_lock(db)

        except RuntimeError:
            print("Concurrent acquisition prevention: passed")

        else:
            raise AssertionError(
                "Duplicate lock was allowed"
            )

        try:
            release_registry_lock(db, "invalid_owner")

        except RuntimeError:
            print("Unauthorized release prevention: passed")

        else:
            raise AssertionError(
                "Invalid owner released the lock"
            )

        assert db["registry_locks"].find_one({
            "_id": LOCK_ID,
            "owner": owner
        }) is not None

        print("Lock ownership protection: passed")

        release_registry_lock(db, owner)
        owner = None

        print("Lock release: passed")

        owner = acquire_registry_lock(db)

        print("Lock reacquisition: passed")

        release_registry_lock(db, owner)
        owner = None

        assert db["registry_locks"].find_one({
            "_id": LOCK_ID
        }) is None

        print("Lock cleanup: passed")

        print("\nAll registry lock tests passed")
        print("No weather models modified")

    finally:
        try:
            if owner is not None:
                release_registry_lock(db, owner)

        finally:
            client.close()


if __name__ == "__main__":
    main()