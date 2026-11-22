import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validate_release import changelog_has, classify, latest_status_is_success  # noqa: E402


class ClassifyTest(unittest.TestCase):
    def test_main_goes_to_dev(self):
        target = classify("refs/heads/main", "1a2b3c4")
        self.assertEqual((target.environment, target.version), ("dev", "main-1a2b3c4"))

    def test_release_candidate_goes_to_staging(self):
        target = classify("refs/tags/v1.4.0-rc.2", "1a2b3c4")
        self.assertEqual((target.environment, target.version), ("staging", "1.4.0-rc.2"))

    def test_final_tag_goes_to_prod(self):
        target = classify("refs/tags/v1.4.0", "1a2b3c4")
        self.assertEqual((target.environment, target.version), ("prod", "1.4.0"))

    def test_other_refs_are_rejected(self):
        for ref in ("refs/heads/feature/x", "refs/tags/v1.4", "refs/tags/v1.4.0-beta", "refs/tags/release-1"):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                classify(ref, "1a2b3c4")


class ChangelogTest(unittest.TestCase):
    changelog = "# Changelog\n\n## [Unreleased]\n\n## [1.4.0] - 2026-11-23\n- thing\n\n## v1.3.0\n"

    def test_finds_bracketed_and_plain_headings(self):
        self.assertTrue(changelog_has(self.changelog, "1.4.0"))
        self.assertTrue(changelog_has(self.changelog, "1.3.0"))

    def test_does_not_match_prefix_of_other_version(self):
        self.assertFalse(changelog_has(self.changelog, "1.4"))
        self.assertFalse(changelog_has(self.changelog, "1.5.0"))


class DeploymentStatusTest(unittest.TestCase):
    def test_only_latest_status_counts(self):
        self.assertTrue(latest_status_is_success([{"state": "success"}, {"state": "in_progress"}]))
        self.assertFalse(latest_status_is_success([{"state": "failure"}, {"state": "success"}]))
        self.assertFalse(latest_status_is_success([]))


if __name__ == "__main__":
    unittest.main()
