import unittest
import pandas as pd

from cbms2027.attach_ptbxl_links import merge_verified


class TestAttachPTBXL(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "record_id": ["ptb-xl:HR00001", "ptb-xl:HR00002", "ptb-xl:HR00003"],
            "dataset": "ptb-xl", "patient_id": "", "group_is_record": True})
        self.links = pd.DataFrame({
            "record_id": ["ptb-xl:HR00001", "ptb-xl:HR00002"],
            "patient_id": ["ptb-xl:13.0", "ptb-xl:13.0"], "strat_fold": [3, 3]})

    def test_partial_does_not_invent_patient_id(self):
        out = merge_verified(self.frame, self.links)
        self.assertEqual(list(out.group_is_record), [False, False, True])
        self.assertTrue(pd.isna(out.patient_id.iloc[2]))
        self.assertTrue(pd.isna(out.ptbxl_original_strat_fold.iloc[2]))
        self.assertEqual(out.patient_id.iloc[0], out.patient_id.iloc[1])

    def test_duplicate_links_rejected(self):
        with self.assertRaises(ValueError):
            merge_verified(self.frame, pd.concat([self.links, self.links]))

    def test_conflicting_original_folds_rejected(self):
        self.links.loc[1, "strat_fold"] = 4
        with self.assertRaises(ValueError):
            merge_verified(self.frame, self.links)

    def test_no_overwriting(self):
        self.frame.loc[0, "patient_id"] = "already-known"
        with self.assertRaises(ValueError):
            merge_verified(self.frame, self.links)


if __name__ == "__main__":
    unittest.main()
