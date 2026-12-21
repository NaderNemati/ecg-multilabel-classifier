import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from cbms2027.cv_paired import ap_plan, weighted_ap, patient_groups


class TestCVPaired(unittest.TestCase):
    def test_weighted_ap_ties_unknown_zero_weight(self):
        y=np.array([1,0,1,0,1,-1,0,1])
        p=np.array([.5,.5,.5,.2,.9,.99,.3,.2])
        g=np.array([0,1,2,2,3,4,0,1])
        weights=np.array([2,0,1,3,4])
        known=y>=0
        self.assertAlmostEqual(weighted_ap(ap_plan(y,p,g),weights),
            average_precision_score(y[known],p[known],sample_weight=weights[g[known]]))

    def test_missing_support(self):
        self.assertIsNone(weighted_ap(ap_plan(np.array([1,0]),np.array([.7,.2]),np.array([0,1])),np.array([1,0])))

    def test_group_integrity(self):
        df=pd.DataFrame({"source":["a","a","a"],"fold":[0,0,1],
                         "patient_id":["p","p","q"],"group_is_record":[False]*3})
        groups,strata=patient_groups(df)
        self.assertEqual(groups[0],groups[1])
        self.assertEqual(sum(map(len,strata)),2)
        df.loc[1,"fold"]=1
        with self.assertRaises(ValueError):
            patient_groups(df)
