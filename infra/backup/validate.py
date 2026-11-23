#!/usr/bin/env python3
"""Validate an environment's latest backup run and check every service was backed up recently."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from openroots_backup.catalog import SupabaseCatalog
from openroots_backup.collect import Stack
from openroots_backup.store import S3Store
from openroots_backup.validation import record, stale_services, validate_artifacts

SERVICES = ("database", "mosquitto", "backend", "ingestion", "frontend", "config")


def required(name: str) -> str:
    if not (value := os.getenv(name)):
        raise SystemExit(f"::error::missing environment variable {name}")
    return value


def summary(lines: list[str]) -> None:
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=("dev", "staging", "prod"))
    parser.add_argument("--run-id", help="defaults to the environment's latest run")
    parser.add_argument("--stack-dir", type=Path, help="enables pg_restore --list against the running database")
    parser.add_argument("--freshness-hours", type=float, default=26, help="0 disables the freshness check")
    args = parser.parse_args()

    catalog = SupabaseCatalog(required("SUPABASE_URL"), required("SUPABASE_SERVICE_KEY"))
    store = S3Store(required("BACKUP_BUCKET"), os.getenv("AWS_REGION"))
    problems: list[str] = []

    run_id = args.run_id or (catalog.latest_run(args.env) or {}).get("id")
    if not run_id:
        problems.append(f"no backup run recorded for {args.env}")
    else:
        deep = Stack(args.stack_dir).pg_restore_list if args.stack_dir else None
        with tempfile.TemporaryDirectory(prefix="openroots-validate-") as tmp:
            results = validate_artifacts(catalog.artifacts_for_run(run_id), store, Path(tmp), deep)
        status = record(catalog, run_id, results)
        lines = [f"### Backup validation `{args.env}`: **{status}**", "", f"Run `{run_id}`", "",
                 "| Service | Kind | Result |", "|---|---|---|"]
        lines += [f"| {r.service} | {r.kind} | {'valid' if r.ok else 'FAIL: ' + r.error} |" for r in results]
        summary(lines)
        for r in results:
            print(f"{'VALID' if r.ok else 'FAIL '}  {r.service:<10} {r.kind:<15} {r.error or ''}")
        if status != "validated":
            problems.append(f"run {run_id} failed validation")

    if args.freshness_hours > 0:
        stale = stale_services(catalog.latest_validated(args.env), SERVICES, args.freshness_hours)
        if stale:
            problems.append(f"no validated backup in {args.freshness_hours:g}h for: {', '.join(stale)}")

    for problem in problems:
        print(f"::error::{args.env}: {problem}")
    if problems:
        summary([f"**Flagged:** {p}" for p in problems])
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
