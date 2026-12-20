import tempfile
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import savemat
from cbms2027.manifest import build, assign_folds, split
from cbms2027.data import read_signal, normalize
from cbms2027.augment import original_star,resample
from cbms2027.metrics import scores,fit_thresholds
from cbms2027.paired import bootstrap

class CBMS(unittest.TestCase):
    def test_build_repeated_csv_and_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/"SPH";source.mkdir()
            rows=[]
            for i in range(10):
                p=source/f"rec{i}.mat";savemat(p,{"val":np.ones((12,100))})
                rows.append(dict(path=str(p),fs=250,age=50,gender="F",patient_id=str(i//2),**{"123":i%2,"456":0}))
            f=root/"split.csv";pd.DataFrame(rows).to_csv(f,index=False)
            df=build([f,f],root,"arbitrary",False,{"sph":["123"]})
            self.assertEqual(len(df),10)
            self.assertTrue((df["456"]==-1).all())
            self.assertEqual(read_signal(df.path.iloc[0]).shape,(12,100))
            folds=assign_folds(df,["123","456"])
            tr,va,te=split(df.assign(fold=folds),["123","456"],"cv",0)
            self.assertFalse(set(tr.patient_id)&set(te.patient_id))
            self.assertEqual(sum(map(len,[tr,va,te])),10)
    def test_resample_and_flat_normalization(self):
        self.assertEqual(resample(np.ones((12,100)),500,250).shape,(12,50))
        self.assertTrue(np.isfinite(normalize(np.ones((12,100)),"minmax")).all())
    def test_star_exact_length(self):
        x=np.random.default_rng(42).normal(size=(12,500)).astype("float32")
        y,ok=original_star(x,np.array([20,120,240,350,480]),np.random.default_rng(5))
        self.assertTrue(ok)
        self.assertEqual(x.shape,y.shape)
        np.testing.assert_array_equal(x[:,:20],y[:,:20])
        np.testing.assert_array_equal(x[:,480:],y[:,480:])
    def test_metrics_mask(self):
        y=np.array([[0,-1],[1,-1],[1,-1]])
        p=np.array([[.1,.99],[.9,.01],[.8,.99]])
        m=scores(y,p,["a","b"])
        self.assertEqual(m["macro_ap"],1.)
        self.assertIsNone(m["per_class"]["b"]["auc"])
        self.assertEqual(fit_thresholds(y,p)[1],.5)
    def test_paired_bootstrap(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/"base"; candidate=Path(d)/"candidate"
            y=np.array([[i%2] for i in range(20)])
            df=pd.DataFrame(dict(record_id=[f"r{i}" for i in range(20)],source=["a"]*20,patient_id=[f"p{i}" for i in range(20)],**{"123":y[:,0]}))
            meta=dict(manifest_sha256="x",protocol="loso",fold=0,seed=123,labels=["123"],smoke=False,exploratory=False)
            for path,z in [(base,-(2*y-1)*3),(candidate,(2*y-1)*3)]:
                path.mkdir()
                (path/"run.json").write_text(json.dumps(meta))
                df.to_csv(path/"test_records.csv",index=False)
                np.savez(path/"test_predictions.npz",y=y,logits=z,labels=np.array(["123"]),records=df.record_id.to_numpy(dtype=str))
            result=bootstrap(base,candidate,iterations=20)
            self.assertGreater(result["delta_macro_ap"],0)
            self.assertEqual(result["valid_replicates"],20)
    def test_loso_groups(self):
        df=pd.DataFrame([dict(source=s,patient_id=str(i//2),**{"123":i%2}) for s in ["a","b","c"] for i in range(20)])
        tr,va,te=split(df,["123"],"loso",1)
        self.assertEqual(set(te.source),{"b"})
        self.assertNotIn("b",set(tr.source)|set(va.source))

if __name__=="__main__":unittest.main()
