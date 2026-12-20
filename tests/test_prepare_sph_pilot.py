from pathlib import Path
import tempfile
import unittest
import pandas as pd
from cbms2027.prepare_sph_pilot import prepare

class SPHPilot(unittest.TestCase):
    def test_patient_groups_and_unknown_rows(self):
        rows=[]
        for i in range(41):
            rows.append(dict(path=f"p{i}.npy",source="sph",dataset="sph",
                             patient_id=f"u{i//2}",record_id=f"r{i}",fs=250,age=60,
                             gender="F",units="mv",group_is_record=False,
                             qc_keep_primary=True,candidate_negative_policy="normal-only",
                             annotation_assumed_complete=False,**{"123": (i%2 if i<40 else -1),"456":-1}))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"candidate.csv"
            pd.DataFrame(rows).to_csv(p,index=False)
            out,report=prepare(p)
        self.assertEqual(len(out),40)
        self.assertEqual(report["excluded_all_unknown"],1)
        self.assertEqual(report["labels"],["123"])
        self.assertTrue(report["patient_disjoint"])
        self.assertTrue((out.groupby("patient_id").fold.nunique()==1).all())
        self.assertFalse(report["publication_ready"])
        self.assertNotIn("456",out)

if __name__=="__main__":
    unittest.main()
