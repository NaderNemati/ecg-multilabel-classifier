import unittest
from cbms2027.audit_ptb_links import candidate_index


class PTBLinkTest(unittest.TestCase):
    def test_candidate_names(self):
        manifest = {
            "patient119/s0001_re.hea": "a",
            "patient119/s0001_re.dat": "b",
            "patient095/s0417lre.hea": "c",
            "patient095/s0417lre.dat": "d",
            "patient095/s0417lre.xyz": "e",
        }
        self.assertEqual(candidate_index(manifest), {
            "0001": ["patient119/s0001_re.hea"],
            "0417": ["patient095/s0417lre.hea"]})

    def test_missing_signal(self):
        with self.assertRaises(ValueError):
            candidate_index({"patient119/s0001_re.hea": "a"})
