import unittest
import numpy as np
from src.dataloader.star_pc import star_pc, StarPCConfig


class TestStarPC(unittest.TestCase):
    def setUp(self):
        self.fs = 250
        self.t = np.arange(2500)
        self.p = np.array([250, 500, 780, 1030, 1300, 1550, 1800, 2050, 2300])
        a = sum(np.exp(-((self.t-p)/5)**2) for p in self.p)
        b = .3*np.sin(self.t/30)
        self.x = np.stack([a, b, b-a])

    def test_identity(self):
        y, audit = star_pc(self.x, self.fs, self.p, np.random.default_rng(42),
                           StarPCConfig(time_strength=0, amplitude_strength=0))
        np.testing.assert_array_equal(y, self.x)
        self.assertTrue(audit["accepted"])

    def test_constraints(self):
        y, audit = star_pc(self.x, self.fs, self.p, np.random.default_rng(42))
        self.assertTrue(audit["accepted"])
        self.assertEqual(y.shape, self.x.shape)
        np.testing.assert_allclose(y[2], y[1]-y[0], atol=1e-12)
        self.assertLessEqual(audit["max_rr_relative_change"], .10)
        self.assertLessEqual(audit["max_rr_ratio_change"], .10)
        self.assertLessEqual(audit["max_gain_deviation"], .03+1e-12)
        g = audit["qrs_guard_samples"]
        for p,q in zip(self.p,audit["output_r_peaks"]):
            np.testing.assert_allclose(y[:,q-g:q+g+1],self.x[:,p-g:p+g+1])

    def test_invalid_peaks_fallback(self):
        y, audit = star_pc(self.x, self.fs, [10,20,30], np.random.default_rng(42))
        self.assertFalse(audit["accepted"])
        np.testing.assert_array_equal(y,self.x)

    def test_reproducibility(self):
        a, _ = star_pc(self.x,self.fs,self.p,np.random.default_rng(7))
        b, _ = star_pc(self.x,self.fs,self.p,np.random.default_rng(7))
        np.testing.assert_array_equal(a,b)


if __name__ == "__main__":
    unittest.main()
