import io
import json
import sys
import tarfile
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openroots_backup.artifacts import Artifact, s3_key, sha256_file, verify  # noqa: E402
from openroots_backup.collect import redact_env  # noqa: E402


def make_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pg_dump_magic(self):
        good, bad = self.dir / "good.dump", self.dir / "bad.dump"
        good.write_bytes(b"PGDMP\x01\x0f rest of dump")
        bad.write_bytes(b"-- plain SQL dump")
        self.assertIsNone(verify("pg_dump", good))
        self.assertIn("not a PostgreSQL", verify("pg_dump", bad))

    def test_empty_file_fails_every_kind(self):
        empty = self.dir / "empty"
        empty.write_bytes(b"")
        for kind in ("pg_dump", "tar_gz", "image_manifest", "image_archive", "config"):
            self.assertIsNotNone(verify(kind, empty), kind)

    def test_tar_must_be_readable(self):
        archive = self.dir / "data.tar.gz"
        make_tar(archive, {"data/dynamic-security.json": b"{}"})
        self.assertIsNone(verify("tar_gz", archive))
        truncated = self.dir / "truncated.tar.gz"
        truncated.write_bytes(archive.read_bytes()[:20])
        self.assertIn("unreadable", verify("tar_gz", truncated))

    def test_config_needs_compose_and_env(self):
        archive = self.dir / "config.tar.gz"
        make_tar(archive, {"docker-compose.yml": b"services: {}"})
        self.assertIn(".env.redacted", verify("config", archive))
        make_tar(archive, {"docker-compose.yml": b"services: {}", ".env.redacted": b"A=1"})
        self.assertIsNone(verify("config", archive))

    def test_image_manifest_needs_registry_digest(self):
        manifest = self.dir / "backend-image.json"
        manifest.write_text(json.dumps({"image": "ghcr.io/x/openroots-backend:sha-1", "image_id": "sha256:ab",
                                        "repo_digests": ["ghcr.io/x/openroots-backend@sha256:" + "a" * 64]}))
        self.assertIsNone(verify("image_manifest", manifest))
        manifest.write_text(json.dumps({"image": "local", "image_id": "sha256:ab", "repo_digests": []}))
        self.assertIn("digest", verify("image_manifest", manifest))

    def test_sha256(self):
        path = self.dir / "file"
        path.write_bytes(b"abc")
        self.assertEqual(sha256_file(path), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


class KeysAndRedactionTest(unittest.TestCase):
    def test_s3_key_layout(self):
        when = datetime(2026, 11, 23, tzinfo=timezone.utc)
        self.assertEqual(s3_key("prod", "database", "run-1", "database.dump", when),
                         "prod/database/2026/11/23/run-1/database.dump")

    def test_redacts_secrets_only(self):
        text = "# PASSWORD comment stays\nPOSTGRES_USER=app\nPOSTGRES_PASSWORD='x'\nOPENROOTS_JWT_SECRET=y\nINGESTION_REGISTRY_API_KEY=z\n"
        redacted = redact_env(text)
        self.assertIn("POSTGRES_USER=app", redacted)
        self.assertIn("# PASSWORD comment stays", redacted)
        for secret in ("'x'", "=y", "=z"):
            self.assertNotIn(secret, redacted)

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("x", "zip", Path("x"))


if __name__ == "__main__":
    unittest.main()
