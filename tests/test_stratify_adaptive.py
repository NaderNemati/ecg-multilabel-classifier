import unittest
import numpy as np
import pandas as pd
from cbms2027.stratify_grouped import grouped_multilabel_folds
from cbms2027.adaptive_augmentation import class_aware_probabilities
from cbms2027.data import ECGDataset
from cbms2027.manifest import split
from src.dataloader.star_pc import StarPCConfig, star_pc


class TestExtensions(unittest.TestCase):
    def test_stratified_patient_groups(self):
        rows = []
        for s in ["a", "b"]:
            for p in range(100):
                for i in range(1 + (p%4 == 0)):
                    rows.append({"source":s,"patient_id":str(p),"group_is_record":False,
                                 "123":int(p%5 == 0),"456":1 if p%10 == 0 else (-1 if p%3 == 0 else 0)})
        d = pd.DataFrame(rows)
        f = grouped_multilabel_folds(d, ["123","456"])
        np.testing.assert_array_equal(f, grouped_multilabel_folds(d, ["123","456"]))
        d["fold"] = f
        self.assertTrue((d.groupby(["source","patient_id"]).fold.nunique()==1).all())
        for _, g in d.groupby(["source","fold"]):
            self.assertGreater((g["123"]==1).sum(),0)
            self.assertGreater((g["456"]==1).sum(),0)
        for k in range(5):
            self.assertEqual(sum(map(len, split(d,["123","456"],"cv",k))),len(d))
        d.loc[0,"group_is_record"] = True
        with self.assertRaises(ValueError):
            grouped_multilabel_folds(d,["123","456"])

    def test_class_aware(self):
        y = np.asarray([[1,0]]*80+[[0,1]]*5+[[0,0]]*15)
        p = class_aware_probabilities(y)
        self.assertAlmostEqual(p.mean(), .5, places=10)
        self.assertGreater(p[80],p[0])
        self.assertLessEqual(p.max(),.9)
        self.assertEqual(class_aware_probabilities(y,0).sum(),0)
        c = dict(probability=.5,augmentation_policy="class_aware")
        d = pd.DataFrame(y,columns=["123","456"])
        tr=ECGDataset(d,["123","456"],c,True)
        va=ECGDataset(d,["123","456"],c,False)
        np.testing.assert_allclose(tr.probabilities,p)
        self.assertIsNone(va.probabilities)

    def test_preserve_edges(self):
        p = np.array([200,450,700,950,1200,1450,1700,1950,2200])
        t = np.arange(2500)
        a = sum(np.exp(-((t-q)/5)**2) for q in p)
        b = .3*np.sin(t/30)
        x = np.stack([a,b,b-a])
        y, audit = star_pc(x,250,p,np.random.default_rng(42),StarPCConfig(preserve_edges=True))
        self.assertTrue(audit["accepted"])
        np.testing.assert_array_equal(y[:,:p[0]],x[:,:p[0]])
        np.testing.assert_array_equal(y[:,p[-1]+1:],x[:,p[-1]+1:])
        np.testing.assert_allclose(y[2],y[1]-y[0],atol=1e-12)
        self.assertEqual(y.shape,x.shape)

if __name__ == "__main__":
    unittest.main()
