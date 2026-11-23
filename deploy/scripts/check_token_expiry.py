#!/usr/bin/env python3
"""Enforce the deploy-token policy: expires within 7 days, read:packages scope only."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

ALLOWED_SCOPES = {"read:packages"}


@dataclass
class Verdict:
    status: str  # ok, warn or fail
    messages: list[str]
    expires_at: datetime | None


def parse_expiry(header: str) -> datetime:
    # GitHub sends e.g. "2026-11-30 06:00:00 UTC" or "2026-11-30 11:30:00 +0530".
    for pattern in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M:%S UTC"):
        try:
            parsed = datetime.strptime(header.strip(), pattern)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"unrecognised expiry header: {header!r}")


def evaluate(expiry_header: str | None, scopes_header: str | None, now: datetime,
             max_days: float = 7, warn_hours: float = 48) -> Verdict:
    fail, warn = [], []
    expires_at = None
    if not expiry_header:
        fail.append("token has no expiry date; create one that expires in 7 days")
    else:
        expires_at = parse_expiry(expiry_header)
        left = expires_at - now
        if left <= timedelta(0):
            fail.append(f"token expired at {expires_at:%Y-%m-%d %H:%M} UTC")
        elif left > timedelta(days=max_days, hours=1):
            fail.append(f"token is valid for {left.days} days; policy allows at most {max_days:g}")
        elif left < timedelta(hours=warn_hours):
            warn.append(f"token expires in {left.total_seconds() / 3600:.0f}h; rotate it now")

    scopes = {s.strip() for s in (scopes_header or "").split(",") if s.strip()}
    if extra := scopes - ALLOWED_SCOPES:
        fail.append(f"token has scopes beyond read:packages: {', '.join(sorted(extra))}")
    if not scopes & ALLOWED_SCOPES:
        fail.append("token lacks read:packages")

    status = "fail" if fail else "warn" if warn else "ok"
    return Verdict(status, fail + warn, expires_at)


def fetch_headers(token: str) -> tuple[str | None, str | None]:
    request = urllib.request.Request("https://api.github.com/user", headers={
        "Authorization": f"token {token}", "Accept": "application/vnd.github+json",
    })
    with urllib.request.urlopen(request, timeout=20) as response:
        return (response.headers.get("github-authentication-token-expiration"),
                response.headers.get("x-oauth-scopes"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="GHCR_DEPLOY_TOKEN", help="secret name, for messages only")
    parser.add_argument("--max-days", type=float, default=7)
    parser.add_argument("--warn-hours", type=float, default=48)
    args = parser.parse_args()

    token = os.getenv("TOKEN_TO_CHECK")
    if not token:
        print(f"::error::{args.name} is not set")
        return 1
    try:
        expiry, scopes = fetch_headers(token)
    except urllib.error.HTTPError as error:
        verdict = Verdict("fail", [f"GitHub rejected the token (HTTP {error.code}); it is invalid or expired"], None)
    else:
        verdict = evaluate(expiry, scopes, datetime.now(timezone.utc), args.max_days, args.warn_hours)

    expires = f"{verdict.expires_at:%Y-%m-%d %H:%M} UTC" if verdict.expires_at else "unknown"
    print(f"{args.name}: {verdict.status} (expires {expires})")
    for message in verdict.messages:
        print(f"::{'error' if verdict.status == 'fail' else 'warning'}::{args.name}: {message}")

    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as output:
            output.write(f"status={verdict.status}\nexpires={expires}\n")
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(f"| `{args.name}` | {verdict.status} | {expires} | {'; '.join(verdict.messages) or '—'} |\n")
    return 1 if verdict.status == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
