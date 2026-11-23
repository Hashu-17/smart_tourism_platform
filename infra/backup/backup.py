#!/usr/bin/env python3
"""Back up one OpenRoots environment to S3 and record every artifact in Supabase."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from openroots_backup.artifacts import s3_key, sha256_file
from openroots_backup.catalog import SupabaseCatalog
from openroots_backup.collect import (APP_SERVICES, Stack, collect_broker, collect_config,
                                      collect_database, collect_image)
from openroots_backup.store import S3Store
from openroots_backup.validation import record, validate_artifacts


def required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"::error::missing environment variable {name}")
    return value


def collectors(stack: Stack, workdir: Path, save_images: bool):
    yield "database", lambda: collect_database(stack, workdir)
    yield "mosquitto", lambda: collect_broker(stack, workdir)
    for service in APP_SERVICES:
        yield service, lambda service=service: collect_image(stack, service, workdir, save_images)
    yield "config", lambda: collect_config(stack, workdir)


def write_summary(environment: str, run_id: str, status: str, rows: list[dict]) -> None:
    if not (path := os.getenv("GITHUB_STEP_SUMMARY")):
        return
    lines = [f"### Backup `{environment}`: **{status}**", "", f"Run `{run_id}`", "",
             "| Service | Kind | Size | SHA-256 | Status | Detail |", "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['service']} | {row.get('kind', '')} | {row.get('size', '')} | "
                     f"`{row.get('sha256', '')[:12]}` | {row['status']} | {row.get('error') or ''} |")
    with open(path, "a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=("dev", "staging", "prod"))
    parser.add_argument("--stack-dir", type=Path, required=True)
    parser.add_argument("--reason", default="manual", choices=("scheduled", "pre-deploy", "manual"))
    parser.add_argument("--save-images", action="store_true", help="store full image archives, not just digests")
    parser.add_argument("--report", type=Path, help="write a JSON report here")
    args = parser.parse_args()

    bucket = required("BACKUP_BUCKET")
    catalog = SupabaseCatalog(required("SUPABASE_URL"), required("SUPABASE_SERVICE_KEY"))
    run_url = None
    if os.getenv("GITHUB_RUN_ID"):
        run_url = f"{os.getenv('GITHUB_SERVER_URL')}/{os.getenv('GITHUB_REPOSITORY')}/actions/runs/{os.getenv('GITHUB_RUN_ID')}"
    run_id = catalog.create_run(args.env, args.reason, os.getenv("GITHUB_SHA"), os.getenv("GITHUB_RUN_ID"), run_url)

    stack = Stack(args.stack_dir)
    running = stack.running_services()
    if not {"database", "mosquitto"} <= running:
        catalog.finish_run(run_id, "skipped", "stack is not running")
        print(f"{args.env}: stack not running, nothing to back up (run {run_id} marked skipped)")
        write_summary(args.env, run_id, "skipped", [])
        return 0

    store = S3Store(bucket, os.getenv("AWS_REGION"))
    started = datetime.now(timezone.utc)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix=f"openroots-backup-{args.env}-") as tmp:
        workdir = Path(tmp)
        for service, collect in collectors(stack, workdir, args.save_images):
            try:
                artifact = collect()
                digest = sha256_file(artifact.path)
                size = artifact.path.stat().st_size
                key = s3_key(args.env, service, run_id, artifact.path.name, started)
                store.upload(artifact.path, key, digest)
                artifact_id = catalog.add_artifact(run_id, service, artifact.kind, bucket, key, digest, size)
                rows.append({"id": artifact_id, "service": service, "kind": artifact.kind, "key": key,
                             "sha256": digest, "size": size, "status": "uploaded"})
                print(f"uploaded  {service:<10} {size:>12,} B  s3://{bucket}/{key}")
            except Exception as error:  # keep going: one broken source must not hide the others
                rows.append({"service": service, "status": "failed", "error": str(error)[:300]})
                print(f"::error::{args.env} {service} backup failed: {error}")

        # Read every object back from S3 before calling the run good.
        uploaded = [{"id": r["id"], "service": r["service"], "kind": r["kind"], "s3_key": r["key"],
                     "sha256": r["sha256"]} for r in rows if r["status"] == "uploaded"]
        results = validate_artifacts(uploaded, store, workdir, stack.pg_restore_list)

    by_id = {result.artifact_id: result for result in results}
    for row in rows:
        if result := by_id.get(row.get("id")):
            row["status"], row["error"] = ("validated", None) if result.ok else ("failed", result.error)
    collection_errors = [f"{r['service']}: {r['error']}" for r in rows if "id" not in r]
    status = record(catalog, run_id, results, collection_errors)
    write_summary(args.env, run_id, status, rows)
    if args.report:
        args.report.write_text(json.dumps({"run_id": run_id, "status": status, "artifacts": rows}, indent=2))
    return 0 if status == "validated" else 1


if __name__ == "__main__":
    sys.exit(main())
