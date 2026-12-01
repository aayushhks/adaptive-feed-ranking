import tempfile
import unittest
from pathlib import Path

from feedrank.benchmark import execute
from feedrank.experiment import sample_users


class ReleaseChecks(unittest.TestCase):
    def test_modified_archive_never_writes_results(self):
        with tempfile.TemporaryDirectory() as d:
            archive, output = Path(d)/"archive", Path(d)/"result.json"
            archive.write_bytes(b"not the published archive")
            with self.assertRaisesRegex(ValueError,"differs"):
                execute(archive, output)
            self.assertFalse(output.exists())

    def test_previous_results_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"results"
            out.write_bytes(b"prior run")
            with self.assertRaises(FileExistsError):
                execute(Path(d)/"missing", out)
            self.assertEqual(out.read_bytes(), b"prior run")

    def test_all_users_means_no_label_filter(self):
        self.assertEqual(set(sample_users({3: set(), 7: {11}, 4: {6}}, None, 73)), {3, 4, 7})
