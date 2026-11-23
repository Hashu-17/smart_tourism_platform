import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_token_expiry import evaluate, parse_expiry  # noqa: E402

NOW = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)


class ParseExpiryTest(unittest.TestCase):
    def test_utc_and_offset_formats(self):
        self.assertEqual(parse_expiry("2026-11-30 12:00:00 UTC"), datetime(2026, 11, 30, 12, tzinfo=timezone.utc))
        self.assertEqual(parse_expiry("2026-11-30 17:30:00 +0530"), datetime(2026, 11, 30, 12, tzinfo=timezone.utc))


class EvaluateTest(unittest.TestCase):
    def test_seven_day_read_only_token_passes(self):
        verdict = evaluate("2026-11-30 12:00:00 UTC", "read:packages", NOW)
        self.assertEqual(verdict.status, "ok")

    def test_token_without_expiry_fails(self):
        self.assertEqual(evaluate(None, "read:packages", NOW).status, "fail")

    def test_longer_lifetime_fails(self):
        verdict = evaluate("2026-12-23 12:00:00 UTC", "read:packages", NOW)
        self.assertEqual(verdict.status, "fail")
        self.assertIn("at most 7", verdict.messages[0])

    def test_expired_token_fails(self):
        self.assertEqual(evaluate("2026-11-23 11:00:00 UTC", "read:packages", NOW).status, "fail")

    def test_close_to_expiry_warns(self):
        verdict = evaluate("2026-11-24 12:00:00 UTC", "read:packages", NOW)
        self.assertEqual(verdict.status, "warn")

    def test_extra_scopes_fail(self):
        verdict = evaluate("2026-11-30 12:00:00 UTC", "read:packages, write:packages, repo", NOW)
        self.assertEqual(verdict.status, "fail")
        self.assertIn("repo, write:packages", verdict.messages[0])

    def test_missing_read_packages_fails(self):
        self.assertEqual(evaluate("2026-11-30 12:00:00 UTC", "", NOW).status, "fail")


if __name__ == "__main__":
    unittest.main()
