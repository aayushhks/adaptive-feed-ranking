"""Ensure the published study can be traced to its data, code and serving replay."""
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class EvidenceTest(unittest.TestCase):
    def test_reports_bind_benchmark_sources_archive_and_served_snapshot(self):
        reports = ROOT / "benchmarks"
        primary = json.loads((reports / "sequence-study.json").read_text())
        http = json.loads((reports / "sequence-http.json").read_text())
        original = json.loads((reports / "kuairand-pure.json").read_text())
        self.assertEqual(primary["archive_sha256"], original["archive_sha256"])
        self.assertEqual(primary["input_sha256"], original["comparison"]["input_sha256"])
        self.assertEqual(primary["archive_sha256"], http["archive_sha256"])
        self.assertEqual(primary["reload"]["sha256"], http["snapshot_sha256"])
        for name, expected in (primary["source_sha256"] | {"feedrank/sequence_api.py": http["api_source_sha256"]}).items():
            with self.subTest(path=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)
        self.assertEqual(http["exact_responses"], len(http["policies"]) * (http["known_users"] + http["unknown_users"]))
