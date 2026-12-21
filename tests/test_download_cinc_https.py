import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
from cbms2027.download_cinc_https import inventory, download_dataset, download

class HttpInventory(unittest.TestCase):
    def test_select_and_validate(self):
        h = "a" * 64
        lines = [f"{h}  ./training/ptb/g1/X.mat",
                 f"{h} *training/ptb/g1/X.hea",
                 f"{h}  sources/submission.zip",
                 f"{h}  training/ningbo/g1/X.hea"]
        with patch("cbms2027.download_cinc_https.EXPECTED", {"ptb": 1}):
            files = inventory(lines, ["ptb"])
            self.assertEqual(len(files["ptb"]), 2)
            with self.assertRaises(ValueError):
                inventory(lines[:1], ["ptb"])
            with self.assertRaises(ValueError):
                inventory(lines + [lines[0]], ["ptb"])

    def test_exact_known_ningbo_alias(self):
        h = "a" * 64
        lines = [f"{h} training/ningbo/g13/S23074.hea",
                 f"{h} training/ningbo/g13/JS23074.mat"]
        with patch("cbms2027.download_cinc_https.EXPECTED", {"ningbo": 1}):
            self.assertEqual(len(inventory(lines, ["ningbo"])["ningbo"]), 2)
            with self.assertRaises(ValueError):
                inventory([lines[0], lines[1].replace("JS23074", "JS23075")], ["ningbo"])

    def test_deferred_retried_without_repeating_successes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            attempts = {}
            def fake_get(root, rel, checksum):
                attempts[rel] = attempts.get(rel, 0) + 1
                if rel == "a" and attempts[rel] == 1:
                    raise OSError("HTTP 502")
                return "downloaded"
            with patch("cbms2027.download_cinc_https.get", side_effect=fake_get), patch("cbms2027.download_cinc_https.time.sleep"):
                self.assertTrue(download_dataset(root, "ptb", {"a": "x", "b": "y"}, 1, 2))
            self.assertEqual(attempts, {"a": 2, "b": 1})
            status = json.loads((root / ".download_status/ptb.json").read_text())
            self.assertTrue(status["complete"])
            self.assertEqual(status["verified_files"], 2)

    def test_incomplete_dataset_does_not_stop_next_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("SHA256SUMS.txt", "LICENSE.txt", "RECORDS"):
                (root / name).write_text("metadata")
            with patch("cbms2027.download_cinc_https.inventory", return_value={"ptb": {}, "ningbo": {}}), patch("cbms2027.download_cinc_https.download_dataset", side_effect=[False, True]) as run:
                self.assertFalse(download(root, ["ptb", "ningbo"], 1, True))
                self.assertEqual(run.call_count, 2)

    def test_permanent_failure_never_marked_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch("cbms2027.download_cinc_https.get", side_effect=OSError("502")):
                self.assertFalse(download_dataset(root, "ptb", {"a": "x"}, 1, 1))
            status = json.loads((root / ".download_status/ptb.json").read_text())
            self.assertFalse(status["complete"])
            self.assertEqual(status["verified_files"], 0)
            self.assertIn("a", status["failed_files"])

if __name__ == "__main__":
    unittest.main()
