import tempfile
import unittest
from pathlib import Path
import numpy as np
from cbms2027.prepare_signals import LEADS, calibrate, save_record, digest

class PrepareSignals(unittest.TestCase):
    def test_gain_baseline_order_units(self):
        names = list(reversed(LEADS))
        digital = np.stack([np.arange(100) + 10 for _ in names])
        units = ["uV"] * 11 + ["mV"]
        x = calibrate(digital, names, [2] * 12, [10] * 12, units)
        np.testing.assert_allclose(x[0], np.arange(100) / 2)
        np.testing.assert_allclose(x[1], np.arange(100) / 2000, atol=1e-8)
        with self.assertRaises(ValueError):
            calibrate(digital, names, [0]*12, [10]*12, units)

    def test_write_full_length_and_unknown_patient(self):
        x = np.tile(np.sin(np.arange(1000)/20), (12, 1)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            row = save_record(Path(d), "ptb-xl", "HR00001", x, 500, 60, "F", "123", "SNOMED", "raw.mat")
            self.assertTrue(row["group_is_record"])
            self.assertEqual(row["patient_id"], "")
            self.assertEqual(row["n_samples"], 500)
            y = np.load(row["path"])
            self.assertEqual(y.shape, (12,500))
            self.assertEqual(digest(y, 250), row["signal_sha256"])
            with self.assertRaises(ValueError):
                save_record(Path(d), "ptb-xl", "HR00001", x, 500, 60, "F", "123", "SNOMED", "raw.mat")

if __name__ == "__main__":
    unittest.main()
