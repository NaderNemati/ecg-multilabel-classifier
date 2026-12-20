import unittest
import numpy as np
from cbms2027.audit_ptbxl_links import compare


class PTBXLLinkTest(unittest.TestCase):
    def test_compare(self):
        x=np.arange(24,dtype=np.float32).reshape(12,2)*.001
        self.assertTrue(compare(x,500,x.copy(),500)["verified"])
        self.assertFalse(compare(x,500,x[:,::-1],500)["verified"])
        self.assertFalse(compare(x,500,x,250)["verified"])
        self.assertFalse(compare(x,500,x[:,:1],500)["verified"])

if __name__=="__main__":
    unittest.main()
