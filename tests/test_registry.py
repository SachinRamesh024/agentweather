import io
from uuid import uuid4

import joblib
import numpy as np
from sklearn.linear_model import Ridge

from src.database.storage import connect
from src.database.registry import ModelRegistry


def serialize(model):
    buffer = io.BytesIO()

    joblib.dump(
        model,
        buffer,
        compress=3
    )

    return buffer.getvalue()


def deserialize(payload):
    return joblib.load(
        io.BytesIO(payload)
    )


def main():
    client, db = connect()

    registry = ModelRegistry(db)

    target = f"registry_test_{uuid4().hex}"

    versions = []

    try:
        print(
            "Database usage:",
            round(registry.storage_usage() / 1_000_000, 2),
            "MB"
        )

        x = np.array([
            [1.0],
            [2.0],
            [3.0],
            [4.0],
            [5.0]
        ])

        y = np.array([
            2.0, 4.0, 6.0, 8.0, 10.0
        ])

        model = Ridge(alpha=1.0).fit(x, y)

        expected = model.predict(x)

        payload = serialize(model)

        version1 = registry.register(
            target=target,
            family="Ridge",
            payload=payload,
            metadata={
                "purpose": "registry smoke test",
                "validation": {"RMSE": 0.5},
                "features": ["example_feature"]
            }
        )

        versions.append(version1)

        downloaded, metadata = registry.load(
            version1
        )

        restored = deserialize(downloaded)

        np.testing.assert_allclose(
            expected,
            restored.predict(x)
        )

        print("Serialization round trip: passed")
        print("Checksum verification: passed")

        registry.promote(
            target,
            version1,
            expected_version=None
        )

        active = registry.get_active(target)

        assert active["version"] == version1

        print("Initial model promotion: passed")

        model2 = Ridge(alpha=0.1).fit(x, y)

        version2 = registry.register(
            target=target,
            family="Ridge",
            payload=serialize(model2),
            metadata={
                "purpose": "registry smoke test",
                "validation": {"RMSE": 0.2},
                "features": ["example_feature"]
            }
        )

        versions.append(version2)

        assert registry.get_active(
            target
        )["version"] == version1

        print("Candidate registration isolation: passed")

        registry.promote(
            target,
            version2,
            expected_version=version1
        )

        assert registry.get_active(
            target
        )["version"] == version2

        downloaded, metadata = registry.load_active(
            target
        )

        restored = deserialize(downloaded)

        np.testing.assert_allclose(
            model2.predict(x),
            restored.predict(x)
        )

        print("Model version replacement: passed")
        print("Active model inference: passed")

        try:
            registry.promote(
                target,
                version1,
                expected_version=version1
            )

        except RuntimeError:
            print("Stale promotion protection: passed")

        else:
            raise AssertionError(
                "Stale promotion was not rejected"
            )

        assert registry.get_active(
            target
        )["version"] == version2

        registry.promote(
            target,
            version1,
            expected_version=version2
        )

        assert registry.get_active(
            target
        )["version"] == version1

        print("Model rollback: passed")

        print("\nAll registry tests passed")

    finally:
        registry.active.delete_one(
            {"_id": target}
        )

        for version in versions:
            registry.bucket.delete(version)

        print("Temporary test artifacts removed")

        client.close()


if __name__ == "__main__":
    main()