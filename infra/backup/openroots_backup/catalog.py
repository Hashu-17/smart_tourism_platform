"""Supabase (PostgREST) client for the backup_runs and artifacts tables."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SupabaseCatalog:
    def __init__(self, url: str, key: str):
        self.base = url.rstrip("/") + "/rest/v1"
        self.headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }

    def _request(self, method: str, path: str, body: dict | None = None) -> list[dict]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=self.headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode()
        return json.loads(text) if text else []

    def create_run(self, environment: str, reason: str, git_sha: str | None,
                   gh_run_id: str | None, gh_run_url: str | None) -> str:
        row = self._request("POST", "/backup_runs", {
            "environment": environment, "reason": reason, "git_sha": git_sha,
            "gh_run_id": int(gh_run_id) if gh_run_id else None, "gh_run_url": gh_run_url,
        })
        return row[0]["id"]

    def finish_run(self, run_id: str, status: str, error: str | None = None) -> None:
        self._request("PATCH", f"/backup_runs?id=eq.{run_id}",
                      {"status": status, "finished_at": now_iso(), "error": error})

    def add_artifact(self, run_id: str, service: str, kind: str, bucket: str, key: str,
                     sha256: str, size: int) -> str:
        row = self._request("POST", "/artifacts", {
            "run_id": run_id, "service": service, "kind": kind, "s3_bucket": bucket,
            "s3_key": key, "sha256": sha256, "size_bytes": size,
        })
        return row[0]["id"]

    def set_artifact_status(self, artifact_id: str, status: str, error: str | None = None) -> None:
        body = {"status": status, "error": error}
        if status == "validated":
            body["validated_at"] = now_iso()
        self._request("PATCH", f"/artifacts?id=eq.{artifact_id}", body)

    def artifacts_for_run(self, run_id: str) -> list[dict]:
        return self._request("GET", f"/artifacts?run_id=eq.{run_id}&select=*")

    def latest_run(self, environment: str) -> dict | None:
        query = urllib.parse.urlencode({"environment": f"eq.{environment}", "status": "neq.skipped",
                                        "order": "started_at.desc", "limit": "1"})
        rows = self._request("GET", f"/backup_runs?{query}")
        return rows[0] if rows else None

    def latest_validated(self, environment: str) -> list[dict]:
        return self._request("GET", f"/latest_validated_artifacts?environment=eq.{environment}")
