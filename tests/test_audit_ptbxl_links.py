import unittest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from cbms2027.audit_ptbxl_links import compare, checkpoint, read_previous


class PTBXLLinkTest(unittest.TestCase):
    def test_compare(self):
        x=np.arange(24,dtype=np.float32).reshape(12,2)*.001
        self.assertTrue(compare(x,500,x.copy(),500)["verified"])
        self.assertFalse(compare(x,500,x[:,::-1],500)["verified"])
        self.assertFalse(compare(x,500,x,250)["verified"])
        self.assertFalse(compare(x,500,x[:,:1],500)["verified"])

    def test_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            provenance = {"version": 2, "cinc": "test"}
            self.assertEqual(read_previous(out, provenance, False), {})
            rows = {
                "ptb-xl:HR00001": dict(record_id="ptb-xl:HR00001", patient_id="ptb-xl:1",
                                      strat_fold=3, candidate_original_ecg_id=1, verified=True),
                "ptb-xl:HR00002": dict(record_id="ptb-xl:HR00002", patient_id=None,
                                      strat_fold=None, candidate_original_ecg_id=2, verified=False),
            }
            report = checkpoint(out, rows, 2, 2)
            self.assertEqual(report["verified"], 1)
            self.assertFalse(report["complete_expected_cohort"])
            restored = read_previous(out, provenance, True)
            self.assertTrue(restored["ptb-xl:HR00001"]["verified"])
            self.assertFalse(restored["ptb-xl:HR00002"]["verified"])
            self.assertEqual(len(pd.read_csv(out / "verified_links.csv")), 1)
            with self.assertRaises(ValueError):
                read_previous(out, {"version": 3}, True)
            with self.assertRaises(ValueError):
                read_previous(out, provenance, False)

if __name__=="__main__":
    unittest.main()
