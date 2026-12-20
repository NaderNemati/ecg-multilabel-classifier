import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from scipy.io import savemat
from pathlib import Path
import numpy as np
from cbms2027.prepare_signals import LEADS, calibrate, save_record, digest, challenge_read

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

    def test_explicit_ningbo_header_reference(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "ningbo" / "g13"
            folder.mkdir(parents=True)
            header = folder / "S23074.hea"
            header.touch()
            mat = folder / "JS23074.mat"
            savemat(mat, {"val": np.tile(np.arange(100), (12,1))})
            r = SimpleNamespace(record_name="JS23074", file_name=["JS23074.mat"]*12,
                                sig_name=list(LEADS), adc_gain=[1000]*12,
                                baseline=[0]*12, units=["mV"]*12, sig_len=100,
                                fs=500, comments=["Dx: 123"])
            with patch.dict("sys.modules", {"wfdb": SimpleNamespace(rdheader=lambda _: r)}):
                self.assertEqual(challenge_read(header)[-1], mat)
                r.file_name = ["unrelated.mat"]*12
                with self.assertRaises(ValueError):
                    challenge_read(header)

if __name__ == "__main__":
    unittest.main()
