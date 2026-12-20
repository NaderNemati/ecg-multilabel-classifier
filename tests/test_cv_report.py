import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from cbms2027.cv_report import report_one
from cbms2027.metrics import scores, sigmoid


class CVReportTest(unittest.TestCase):
    def test_complete_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=pd.DataFrame([dict(path=f"/fake/{i}.npy",source="s",patient_id=f"p{i}",
                                 record_id=f"r{i}",fs=250,age=50,gender="F",units="mv",
                                 fold=i//4,**{"123":i%2}) for i in range(20)])
            manifest=root/"manifest.csv"
            d.to_csv(manifest,index=False)
            sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
            for f in range(5):
                p=root/"E0"/"cv"/f"fold_{f}"/"seed_123"
                p.mkdir(parents=True)
                g=d[d.fold==f]
                g[["record_id","source","patient_id","123"]].to_csv(p/"test_records.csv",index=False)
                y=g[["123"]].to_numpy()
                z=(2*y-1)*3.
                np.savez(p/"test_predictions.npz",y=y,logits=z,labels=np.asarray(["123"]),
                         records=g.record_id.to_numpy(dtype=str))
                (p/"run.json").write_text(json.dumps(dict(manifest_sha256=sha,protocol="cv",fold=f,
                                  seed=123,smoke=False,exploratory=True,labels=["123"])))
                (p/"test_metrics.json").write_text(json.dumps(scores(y,sigmoid(z),["123"])))
            r=report_one(manifest,["123"],root,"E0",123)
            self.assertTrue(r["complete"])
            self.assertTrue(r["exploratory"])
            self.assertEqual(r["records"],20)
            self.assertEqual(r["pooled_ranking"]["macro_ap"],1.)
            self.assertEqual(r["fold_summary"]["macro_auc"]["n_folds"],5)
            self.assertFalse(report_one(manifest,["123"],root,"E1",123)["complete"])

if __name__=="__main__":
    unittest.main()
