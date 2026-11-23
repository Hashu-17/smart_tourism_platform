import hashlib
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openroots_backup.validation import record, stale_services, validate_artifacts  # noqa: E402


class FakeStore:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects

    def download(self, key, target):
        if key not in self.objects:
            raise FileNotFoundError(key)
        Path(target).write_bytes(self.objects[key])


class FakeCatalog:
    def __init__(self):
        self.artifacts, self.runs = {}, {}

    def set_artifact_status(self, artifact_id, status, error=None):
        self.artifacts[artifact_id] = (status, error)

    def finish_run(self, run_id, status, error=None):
        self.runs[run_id] = (status, error)


def row(artifact_id, service, kind, key, data):
    return {"id": artifact_id, "service": service, "kind": kind, "s3_key": key,
            "sha256": hashlib.sha256(data).hexdigest()}


class ValidateArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_valid_run_is_marked_validated(self):
        dump = b"PGDMP-dump"
        store = FakeStore({"prod/database/a.dump": dump})
        results = validate_artifacts([row("1", "database", "pg_dump", "prod/database/a.dump", dump)], store, self.dir)
        catalog = FakeCatalog()
        self.assertEqual(record(catalog, "run", results), "validated")
        self.assertEqual(catalog.artifacts["1"], ("validated", None))

    def test_tampered_object_fails_checksum(self):
        store = FakeStore({"k": b"PGDMP-changed"})
        results = validate_artifacts([row("1", "database", "pg_dump", "k", b"PGDMP-original")], store, self.dir)
        self.assertIn("checksum mismatch", results[0].error)

    def test_missing_object_fails_without_crashing(self):
        results = validate_artifacts([row("1", "database", "pg_dump", "gone", b"PGDMP")], FakeStore({}), self.dir)
        self.assertIn("download failed", results[0].error)

    def test_deep_check_runs_for_dumps(self):
        store = FakeStore({"k": b"PGDMP-x"})
        results = validate_artifacts([row("1", "database", "pg_dump", "k", b"PGDMP-x")], store, self.dir,
                                     deep_pg_check=lambda path: "pg_restore --list failed")
        self.assertEqual(results[0].error, "pg_restore --list failed")

    def test_one_failure_fails_the_run(self):
        store = FakeStore({"a": b"PGDMP", "b": b"not a dump"})
        rows = [row("1", "database", "pg_dump", "a", b"PGDMP"), row("2", "database", "pg_dump", "b", b"not a dump")]
        catalog = FakeCatalog()
        self.assertEqual(record(catalog, "run", validate_artifacts(rows, store, self.dir)), "failed")
        self.assertEqual(catalog.runs["run"][0], "failed")
        self.assertEqual(catalog.artifacts["1"][0], "validated")

    def test_empty_run_is_failed(self):
        self.assertEqual(record(FakeCatalog(), "run", []), "failed")


class StaleServicesTest(unittest.TestCase):
    def test_flags_missing_and_old_services(self):
        now = datetime(2026, 11, 23, 12, tzinfo=timezone.utc)
        latest = [
            {"service": "database", "validated_at": (now - timedelta(hours=2)).isoformat()},
            {"service": "mosquitto", "validated_at": (now - timedelta(hours=30)).isoformat().replace("+00:00", "Z")},
        ]
        self.assertEqual(stale_services(latest, ("database", "mosquitto", "backend"), 26, now), ["mosquitto", "backend"])


if __name__ == "__main__":
    unittest.main()
