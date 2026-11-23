"""Collect backup artifacts from a running Compose stack."""

from __future__ import annotations

import gzip
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from .artifacts import Artifact

APP_SERVICES = ("backend", "ingestion", "frontend")
SECRET_KEYS = ("PASSWORD", "SECRET", "TOKEN", "API_KEY")


def redact_env(text: str) -> str:
    lines = []
    for line in text.splitlines():
        key, sep, _ = line.partition("=")
        if sep and not line.lstrip().startswith("#") and any(marker in key.upper() for marker in SECRET_KEYS):
            line = f"{key}=<redacted>"
        lines.append(line)
    return "\n".join(lines) + "\n"


class Stack:
    def __init__(self, stack_dir: Path):
        self.dir = stack_dir
        self.compose = [
            "docker", "compose", "--project-directory", str(stack_dir),
            "-f", str(stack_dir / "docker-compose.yml"), "--env-file", str(stack_dir / ".env"),
        ]

    def _run(self, *args: str, stdout=subprocess.PIPE, stdin=None) -> subprocess.CompletedProcess:
        result = subprocess.run([*self.compose, *args], stdout=stdout, stdin=stdin, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise RuntimeError(f"docker compose {' '.join(args[:3])} failed: {result.stderr.decode(errors='replace').strip()}")
        return result

    def running_services(self) -> set[str]:
        if not (self.dir / "docker-compose.yml").exists():
            return set()
        output = self._run("ps", "--format", "json").stdout.decode().strip()
        rows = json.loads(output) if output.startswith("[") else [json.loads(l) for l in output.splitlines() if l.strip()]
        return {row["Service"] for row in rows if row.get("State") == "running"}

    def exec_to_file(self, service: str, command: str, target: Path) -> None:
        with target.open("wb") as handle:
            self._run("exec", "-T", service, "sh", "-c", command, stdout=handle)

    def pg_restore_list(self, dump: Path) -> str | None:
        """Ask the database container's pg_restore to read the dump's table of contents."""
        with dump.open("rb") as handle:
            result = subprocess.run([*self.compose, "exec", "-T", "database", "pg_restore", "--list"],
                                    stdin=handle, capture_output=True)
        if result.returncode != 0:
            return f"pg_restore --list failed: {result.stderr.decode(errors='replace').strip()[:200]}"
        return None

    def image_of(self, service: str) -> str:
        output = self._run("images", service, "--format", "json").stdout.decode().strip()
        rows = json.loads(output) if output.startswith("[") else [json.loads(l) for l in output.splitlines() if l.strip()]
        if not rows:
            raise RuntimeError(f"no image found for {service}")
        row = rows[0]
        return f"{row['Repository']}:{row['Tag']}"


def collect_database(stack: Stack, workdir: Path) -> Artifact:
    path = workdir / "database.dump"
    stack.exec_to_file("database", 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc', path)
    return Artifact("database", "pg_dump", path)


def collect_broker(stack: Stack, workdir: Path) -> Artifact:
    path = workdir / "mosquitto-data.tar.gz"
    stack.exec_to_file("mosquitto", "tar -czf - -C /mosquitto data", path)
    return Artifact("mosquitto", "tar_gz", path)


def collect_image(stack: Stack, service: str, workdir: Path, save: bool) -> Artifact:
    image = stack.image_of(service)
    inspect = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, check=True)
    details = json.loads(inspect.stdout)[0]
    if save:
        path = workdir / f"{service}-image.tar.gz"
        with subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE) as process, \
                gzip.open(path, "wb") as archive:
            shutil.copyfileobj(process.stdout, archive)
        if process.returncode != 0:
            raise RuntimeError(f"docker save {image} failed")
        return Artifact(service, "image_archive", path)
    path = workdir / f"{service}-image.json"
    path.write_text(json.dumps({
        "service": service,
        "image": image,
        "image_id": details["Id"],
        "repo_digests": details.get("RepoDigests", []),
        "created": details.get("Created"),
        "labels": (details.get("Config") or {}).get("Labels") or {},
    }, indent=2), encoding="utf-8")
    return Artifact(service, "image_manifest", path)


def collect_config(stack: Stack, workdir: Path) -> Artifact:
    path = workdir / "stack-config.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ("docker-compose.yml", "release.json"):
            if (stack.dir / name).exists():
                archive.add(stack.dir / name, arcname=name)
        redacted = redact_env((stack.dir / ".env").read_text(encoding="utf-8-sig")).encode()
        info = tarfile.TarInfo(".env.redacted")
        info.size = len(redacted)
        archive.addfile(info, io.BytesIO(redacted))
    return Artifact("config", "config", path)
