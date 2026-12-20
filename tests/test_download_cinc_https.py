import unittest
from unittest.mock import patch
from cbms2027.download_cinc_https import inventory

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

if __name__ == "__main__":
    unittest.main()
