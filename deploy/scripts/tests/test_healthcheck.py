import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from healthcheck import parse_compose_ps, read_env_file  # noqa: E402


class ParseComposePsTest(unittest.TestCase):
    def test_json_array(self):
        rows = parse_compose_ps('[{"Service": "database", "State": "running"}]')
        self.assertEqual(rows[0]["Service"], "database")

    def test_one_object_per_line(self):
        output = '{"Service": "database", "State": "running"}\n{"Service": "backend", "State": "exited"}\n'
        self.assertEqual([row["Service"] for row in parse_compose_ps(output)], ["database", "backend"])

    def test_empty(self):
        self.assertEqual(parse_compose_ps("  \n"), [])


class ReadEnvFileTest(unittest.TestCase):
    def test_skips_comments_and_strips_quotes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text('# comment\nA=1\n\nB="two=2"\nnot a pair\n', encoding="utf-8")
            self.assertEqual(read_env_file(path), {"A": "1", "B": "two=2"})


if __name__ == "__main__":
    unittest.main()
