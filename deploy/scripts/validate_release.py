#!/usr/bin/env python3
"""Decide which environment a ref deploys to and check the release is allowed to go there."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

RC_TAG = re.compile(r"^refs/tags/v(\d+\.\d+\.\d+)-rc\.(\d+)$")
FINAL_TAG = re.compile(r"^refs/tags/v(\d+\.\d+\.\d+)$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
SERVICES = ("backend", "ingestion", "frontend")


@dataclass
class Target:
    environment: str
    version: str


@dataclass
class Report:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


def classify(ref: str, short_sha: str) -> Target:
    if ref == "refs/heads/main":
        return Target("dev", f"main-{short_sha}")
    if match := RC_TAG.match(ref):
        return Target("staging", f"{match.group(1)}-rc.{match.group(2)}")
    if match := FINAL_TAG.match(ref):
        return Target("prod", match.group(1))
    raise ValueError(f"{ref} does not deploy anywhere: use main, vX.Y.Z-rc.N or vX.Y.Z")


def changelog_has(changelog: str, version: str) -> bool:
    pattern = rf"^## \[?v?{re.escape(version)}\]?(\s|$)"
    return re.search(pattern, changelog, flags=re.MULTILINE) is not None


def latest_status_is_success(statuses: list[dict]) -> bool:
    # The API returns statuses newest first.
    return bool(statuses) and statuses[0].get("state") == "success"


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True)


def github_get(path: str) -> list | dict:
    request = urllib.request.Request(
        f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def check_on_main(report: Report, sha: str) -> None:
    result = git("merge-base", "--is-ancestor", sha, "origin/main")
    report.add("commit is on main", result.returncode == 0, sha[:12])


def check_images(report: Report, registry: str, tag: str) -> None:
    for service in SERVICES:
        image = f"{registry}/openroots-{service}:{tag}"
        result = subprocess.run(
            ["docker", "buildx", "imagetools", "inspect", image, "--format", "{{json .Manifest.Digest}}"],
            capture_output=True, text=True,
        )
        digest = result.stdout.strip().strip('"')
        ok = result.returncode == 0 and bool(DIGEST.match(digest))
        report.add(f"image {service}", ok, digest[:19] if ok else (result.stderr.strip() or "not found")[:120])


def check_promoted_from_staging(report: Report, repo: str, sha: str, version: str) -> None:
    rc_tags = git("tag", "--points-at", sha).stdout.split()
    has_rc = any(tag.startswith(f"v{version}-rc.") for tag in rc_tags)
    report.add("release candidate tag on same commit", has_rc, ", ".join(rc_tags) or "none")

    deployments = github_get(f"/repos/{repo}/deployments?environment=staging&sha={sha}&per_page=20")
    succeeded = any(
        latest_status_is_success(github_get(f"/repos/{repo}/deployments/{d['id']}/statuses?per_page=1"))
        for d in deployments
    )
    report.add("deployed to staging successfully", succeeded, f"{len(deployments)} staging deployment(s) of {sha[:12]}")


def write_outputs(target: Target) -> None:
    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as output:
            output.write(f"environment={target.environment}\nversion={target.version}\n")


def write_summary(target: Target, report: Report) -> None:
    if not (path := os.getenv("GITHUB_STEP_SUMMARY")):
        return
    lines = [f"### Release validation: `{target.version}` → **{target.environment}**", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {name} | {'pass' if ok else 'FAIL'} | {detail} |" for name, ok, detail in report.checks]
    with open(path, "a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("classify", help="print the target environment for a ref")
    plan.add_argument("--ref", required=True)
    plan.add_argument("--sha", required=True)
    check = sub.add_parser("check", help="run the release gates for a ref")
    check.add_argument("--ref", required=True)
    check.add_argument("--sha", required=True)
    check.add_argument("--registry", required=True)
    check.add_argument("--image-tag", required=True)
    check.add_argument("--repo", required=True)
    check.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    args = parser.parse_args()

    try:
        target = classify(args.ref, args.sha[:7])
    except ValueError as error:
        print(f"::error::{error}")
        return 1

    if args.command == "classify":
        write_outputs(target)
        print(f"{args.ref} → {target.environment} ({target.version})")
        return 0

    report = Report()
    check_on_main(report, args.sha)
    check_images(report, args.registry, args.image_tag)
    if target.environment == "prod":
        text = args.changelog.read_text(encoding="utf-8") if args.changelog.exists() else ""
        report.add("CHANGELOG entry", changelog_has(text, target.version), f"## [{target.version}]")
        check_promoted_from_staging(report, args.repo, args.sha, target.version)

    for name, ok, detail in report.checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<38} {detail}")
    write_summary(target, report)
    if not report.ok:
        print(f"::error::{target.version} is not releasable to {target.environment}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
