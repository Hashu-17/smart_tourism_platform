#!/usr/bin/env python3
"""Wait until a deployed stack's containers are healthy and its endpoints answer."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SERVICES = ("database", "mosquitto", "backend", "ingestion", "frontend")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def parse_compose_ps(output: str) -> list[dict]:
    # Compose prints a JSON array on older releases and JSON lines on newer ones.
    output = output.strip()
    if not output:
        return []
    if output.startswith("["):
        return json.loads(output)
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def container_checks(project: str, compose_file: Path | None) -> list[Check]:
    command = ["docker", "compose", "-p", project]
    if compose_file:
        command += ["-f", str(compose_file)]
    command += ["ps", "--all", "--format", "json"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return [Check("containers", False, result.stderr.strip() or "docker compose ps failed")]

    by_service = {entry.get("Service"): entry for entry in parse_compose_ps(result.stdout)}
    checks = []
    for service in SERVICES:
        entry = by_service.get(service)
        if entry is None:
            checks.append(Check(f"container:{service}", False, "not created"))
            continue
        state = entry.get("State", "")
        health = entry.get("Health", "")
        ok = state == "running" and health in ("", "healthy")
        detail = state + (f" ({health})" if health else "")
        checks.append(Check(f"container:{service}", ok, detail))
    return checks


def http_check(name: str, url: str, expect_json_status: str | None = None) -> Check:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = response.read(65536)
            if response.status != 200:
                return Check(name, False, f"HTTP {response.status}")
            if expect_json_status:
                status = json.loads(body).get("status")
                if status != expect_json_status:
                    return Check(name, False, f"status={status}")
            return Check(name, True, "HTTP 200")
    except (urllib.error.URLError, OSError, ValueError) as error:
        return Check(name, False, str(error))


def endpoint_checks(env: dict[str, str], host: str) -> list[Check]:
    return [
        http_check("http:backend", f"http://{host}:{env['BACKEND_PORT']}/actuator/health", "UP"),
        http_check("http:ingestion", f"http://{host}:{env['INGESTION_PORT']}/health"),
        http_check("http:frontend", f"http://{host}:{env['FRONTEND_PORT']}/"),
    ]


def write_summary(project: str, checks: list[Check], elapsed: float) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = [f"### Health check: `{project}` ({elapsed:.0f}s)", "", "| Check | Result | Detail |", "|---|---|---|"]
    for check in checks:
        lines.append(f"| {check.name} | {'pass' if check.ok else 'FAIL'} | {check.detail} |")
    with open(path, "a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--compose-file", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--timeout", type=int, default=240, help="seconds to wait for everything to pass")
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()

    env = read_env_file(args.env_file)
    project = env["COMPOSE_PROJECT_NAME"]
    started = time.monotonic()
    deadline = started + args.timeout

    while True:
        checks = container_checks(project, args.compose_file) + endpoint_checks(env, args.host)
        failing = [check for check in checks if not check.ok]
        if not failing or time.monotonic() >= deadline:
            break
        print(f"waiting on: {', '.join(f'{c.name} [{c.detail}]' for c in failing)}", flush=True)
        time.sleep(args.interval)

    elapsed = time.monotonic() - started
    for check in checks:
        print(f"{'PASS' if check.ok else 'FAIL'}  {check.name:<22} {check.detail}")
    write_summary(project, checks, elapsed)

    if failing:
        print(f"{project}: {len(failing)} check(s) still failing after {args.timeout}s", file=sys.stderr)
        return 1
    print(f"{project}: healthy after {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
