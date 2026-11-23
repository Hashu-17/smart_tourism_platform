"""Re-read stored artifacts from S3 and decide whether a backup run can be trusted."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from .artifacts import sha256_file, verify


@dataclass
class Result:
    artifact_id: str
    service: str
    kind: str
    error: str | None

    @property
    def ok(self) -> bool:
        return self.error is None


def validate_artifacts(rows: list[dict], store, workdir: Path,
                       deep_pg_check: Callable[[Path], str | None] | None = None) -> list[Result]:
    results = []
    for row in rows:
        target = workdir / f"{row['id']}-{Path(row['s3_key']).name}"
        try:
            store.download(row["s3_key"], target)
            actual = sha256_file(target)
            if actual != row["sha256"]:
                error = f"checksum mismatch: catalog {row['sha256'][:12]}, stored {actual[:12]}"
            else:
                error = verify(row["kind"], target)
                if error is None and deep_pg_check and row["kind"] == "pg_dump":
                    error = deep_pg_check(target)
        except Exception as exc:  # a missing or unreadable object is a failed artifact, not a crash
            error = f"download failed: {exc}"
        finally:
            target.unlink(missing_ok=True)
        results.append(Result(row["id"], row["service"], row["kind"], error))
    return results


def record(catalog, run_id: str, results: list[Result], extra_errors: list[str] = ()) -> str:
    for result in results:
        catalog.set_artifact_status(result.artifact_id, "validated" if result.ok else "failed", result.error)
    failures = [f"{r.service}: {r.error}" for r in results if not r.ok] + list(extra_errors)
    status = "validated" if results and not failures else "failed"
    error = ("; ".join(failures) or "run has no artifacts")[:1000] if status == "failed" else None
    catalog.finish_run(run_id, status, error)
    return status


def stale_services(latest: list[dict], services: tuple[str, ...], max_age_hours: float,
                   now: datetime | None = None) -> list[str]:
    now = now or datetime.now(timezone.utc)
    newest = {row["service"]: datetime.fromisoformat(row["validated_at"].replace("Z", "+00:00")) for row in latest}
    limit = timedelta(hours=max_age_hours)
    return [service for service in services if service not in newest or now - newest[service] > limit]
