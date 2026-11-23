"""Artifact model, checksums and per-kind integrity checks."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
KINDS = ("pg_dump", "tar_gz", "image_manifest", "image_archive", "config")


@dataclass
class Artifact:
    service: str
    kind: str
    path: Path

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown artifact kind: {self.kind}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def s3_key(environment: str, service: str, run_id: str, filename: str, when: datetime) -> str:
    return f"{environment}/{service}/{when:%Y/%m/%d}/{run_id}/{filename}"


def _check_pg_dump(path: Path) -> str | None:
    with path.open("rb") as handle:
        if handle.read(5) != b"PGDMP":
            return "not a PostgreSQL custom-format dump"
    return None


def _tar_members(path: Path) -> list[str]:
    with tarfile.open(path, "r:*") as archive:
        return archive.getnames()


def _check_tar(path: Path, required: tuple[str, ...] = ()) -> str | None:
    try:
        names = _tar_members(path)
    except (tarfile.TarError, OSError, EOFError) as error:
        return f"unreadable archive: {error}"
    if not names:
        return "archive is empty"
    missing = [name for name in required if not any(n == name or n.endswith("/" + name) for n in names)]
    return f"archive is missing {', '.join(missing)}" if missing else None


def _check_image_manifest(path: Path) -> str | None:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        return f"invalid JSON: {error}"
    digests = manifest.get("repo_digests") or []
    if not manifest.get("image") or not manifest.get("image_id"):
        return "manifest has no image or image_id"
    if not any(DIGEST.search(d) for d in digests):
        return "manifest has no registry digest"
    return None


def verify(kind: str, path: Path) -> str | None:
    """Return None when the file looks like a valid artifact of this kind, else the reason."""
    if not path.exists() or path.stat().st_size == 0:
        return "file is empty or missing"
    if kind == "pg_dump":
        return _check_pg_dump(path)
    if kind == "tar_gz":
        return _check_tar(path)
    if kind == "image_archive":
        return _check_tar(path, ("manifest.json",))
    if kind == "config":
        return _check_tar(path, ("docker-compose.yml", ".env.redacted"))
    if kind == "image_manifest":
        return _check_image_manifest(path)
    return f"unknown kind {kind}"
