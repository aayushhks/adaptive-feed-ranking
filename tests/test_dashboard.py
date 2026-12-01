import json
import tempfile
import unittest
from pathlib import Path

from dashboard.build import ASSETS, REPORTS, ROOT, build


class DashboardBuild(unittest.TestCase):
    def test_only_static_assets_and_exact_aggregate_reports_are_deployed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = build(tmp)
            self.assertEqual(
                {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()},
                set(ASSETS) | {"reports/" + name for name in REPORTS},
            )
            for name in REPORTS:
                self.assertEqual((out / "reports" / name).read_bytes(), (ROOT / "benchmarks" / name).read_bytes())
            report, reload = [json.loads((out / "reports" / name).read_text()) for name in REPORTS]
            self.assertEqual(report["archive_sha256"], reload["dataset_sha256"])

    def test_never_serve_unrelated_files_in_an_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / "training.csv"
            private.write_text("keep local")
            with self.assertRaisesRegex(ValueError, "unrelated"):
                build(tmp)
            self.assertEqual(private.read_text(), "keep local")

    def test_protect_source_and_local_data(self):
        for path in (ROOT, ROOT / "benchmarks", ROOT / "data" / "nested"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                build(path)
