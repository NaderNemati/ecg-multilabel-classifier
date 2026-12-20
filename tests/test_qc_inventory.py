import unittest
import pandas as pd
from cbms2027.qc_inventory import audit

def rec(i, native, resampled, patient="p", labels="1;22", amp=1., dataset="sph"):
    return dict(record_id=f"r{i}",path=f"p{i}.npy",dataset=dataset,source=dataset,
                patient_id=patient,raw_labels=labels,label_system="AHA",units="mv",
                native_signal_sha256=f"{native:064x}",signal_sha256=f"{resampled:064x}",
                max_abs_mv=amp,flat_leads=0,group_is_record=not bool(patient))

class QC(unittest.TestCase):
    def test_duplicates_conflicts_and_thresholds(self):
        df=pd.DataFrame([rec(1,1,1),rec(2,1,1,labels="22;1"),
                         rec(3,3,3),rec(4,3,3,labels="50"),
                         rec(5,5,5,amp=30),rec(6,6,6)])
        result, report=audit(df,20,(50,100))
        self.assertEqual(report["duplicate_groups"],2)
        self.assertEqual(report["deduplicated_records"],3)
        self.assertEqual(report["primary_retained"],2)
        self.assertEqual(report["retained_by_threshold"]["50mv"],3)
        self.assertEqual(result.loc[result.record_id=="r4","duplicate_status"].iloc[0],"quarantine_labels")
        self.assertNotIn("qc_keep_primary",df.columns)

    def test_transitive_mixed_identity(self):
        df=pd.DataFrame([rec(1,1,1),rec(2,1,2),rec(3,3,2,patient="other")])
        result, report=audit(df,20)
        self.assertEqual(report["duplicate_groups"],1)
        self.assertEqual(report["primary_retained"],0)
        self.assertTrue((result.duplicate_status=="quarantine_identity").all())

if __name__ == "__main__":
    unittest.main()
