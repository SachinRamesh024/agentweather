import hashlib
import io
from datetime import datetime, timezone

from bson import ObjectId
from gridfs import GridFSBucket
from pymongo.errors import DuplicateKeyError


BUCKET = "model_artifacts"
STORAGE_BUDGET = 350_000_000


def utc_now():
    return datetime.now(timezone.utc)


class ModelRegistry:
    def __init__(self, db):
        self.db = db

        self.bucket = GridFSBucket(
            db, bucket_name=BUCKET
        )

        self.versions = db[f"{BUCKET}.files"]
        self.active = db["active_models"]

    def storage_usage(self):
        stats = self.db.command("dbStats")

        return int(
            stats["dataSize"] + stats["indexSize"]
        )

    def register(self, target, family, payload, metadata):
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("Invalid model artifact")

        size = len(payload)
        used = self.storage_usage()

        if used + size > STORAGE_BUDGET:
            raise RuntimeError(
                "Registry storage budget exceeded"
            )

        version = ObjectId()

        checksum = hashlib.sha256(
            payload
        ).hexdigest()

        information = {
            "target": target,
            "family": family,
            "created_at": utc_now(),
            "size_bytes": size,
            "sha256": checksum,
            "details": metadata
        }

        self.bucket.upload_from_stream_with_id(
            version,
            f"{target}_{version}.bin",
            io.BytesIO(payload),
            metadata=information
        )

        print(
            f"Registered {target} | "
            f"{family} | "
            f"{size / 1024:.2f} KB"
        )

        return version

    def get_version(self, version):
        document = self.versions.find_one(
            {"_id": version}
        )

        if document is None:
            raise KeyError(
                f"Model version not found: {version}"
            )

        return document

    def load(self, version):
        document = self.get_version(version)

        buffer = io.BytesIO()

        self.bucket.download_to_stream(
            version, buffer
        )

        payload = buffer.getvalue()

        expected = document["metadata"]["sha256"]

        actual = hashlib.sha256(
            payload
        ).hexdigest()

        if actual != expected:
            raise RuntimeError(
                "Model artifact checksum mismatch"
            )

        if len(payload) != document["metadata"]["size_bytes"]:
            raise RuntimeError(
                "Model artifact size mismatch"
            )

        return payload, document["metadata"]

    def get_active(self, target):
        return self.active.find_one(
            {"_id": target}
        )

    def promote(self, target, version, expected_version):
        document = self.get_version(version)

        metadata = document["metadata"]

        if metadata["target"] != target:
            raise ValueError("Model target mismatch")

        self.load(version)

        record = {
            "version": version,
            "previous_version": expected_version,
            "family": metadata["family"],
            "promoted_at": utc_now()
        }

        if expected_version is None:
            try:
                self.active.insert_one({
                    "_id": target,
                    **record
                })

            except DuplicateKeyError as exc:
                raise RuntimeError(
                    "Active model changed before promotion"
                ) from exc

        else:
            result = self.active.update_one(
                {
                    "_id": target,
                    "version": expected_version
                },
                {"$set": record}
            )

            if result.matched_count != 1:
                raise RuntimeError(
                    "Active model changed before promotion"
                )

        print(
            f"Promoted {target}: "
            f"{metadata['family']} | {version}"
        )

    def load_active(self, target):
        record = self.get_active(target)

        if record is None:
            raise KeyError(
                f"No active model for {target}"
            )

        return self.load(record["version"])

    def list_active(self):
        return list(
            self.active.find().sort("_id", 1)
        )