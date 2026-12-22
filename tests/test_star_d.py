import numpy as np
import unittest
from scipy.ndimage import gaussian_filter1d
from src.dataloader.star_d import star_d, StarDConfig
from cbms2027 import augment as aug


def fixture():
    rng=np.random.default_rng(42)
    x=gaussian_filter1d(rng.normal(size=(12,1250)),sigma=3,axis=-1).astype(np.float32)
    x[2]=x[1]-x[0]
    x[3]=-(x[0]+x[1])/2
    x[4]=x[0]-x[1]/2
    x[5]=x[1]-x[0]/2
    return x,np.array([100,350,600,850,1100])


class TestStarD(unittest.TestCase):
    def test_invariants(self):
        for cfg in [StarDConfig(amplitude_strength=0),StarDConfig(time_strength=0),
                    StarDConfig(),StarDConfig(relative_budget=.05)]:
            with self.subTest(cfg=cfg):
                x,p=fixture()
                y,a=star_d(x,250,p,np.random.default_rng(4),cfg,[(180,200)])
                assert a['accepted'] and y.shape==x.shape and y.dtype==x.dtype
                assert np.isfinite(y).all() and np.any(y!=x)
                assert a['output_r_peaks']==p.tolist()
                assert a['min_grid_step']>=1-cfg.time_strength/2-1e-10
                assert a['max_grid_step']<=1+cfg.time_strength/2+1e-10
                assert a['max_gain_deviation']<=np.expm1(cfg.amplitude_strength)+1e-10
                for start,end in a['protected_intervals']:
                    np.testing.assert_array_equal(y[:,start:end+1],x[:,start:end+1])
                np.testing.assert_allclose(y[2],y[1]-y[0],atol=1e-6)
                np.testing.assert_allclose(y[3],-(y[0]+y[1])/2,atol=1e-6)
                np.testing.assert_allclose(y[4],y[0]-y[1]/2,atol=1e-6)
                np.testing.assert_allclose(y[5],y[1]-y[0]/2,atol=1e-6)
                if cfg.relative_budget is not None:
                    assert a['relative_peak_change']<=cfg.relative_budget
                if cfg.time_strength==0:
                    assert a['max_displacement_samples']==0
                if cfg.amplitude_strength==0:
                    assert a['max_gain_deviation']==0
                z,b=star_d(x,250,p,np.random.default_rng(4),cfg,[(180,200)])
                np.testing.assert_array_equal(y,z)
                assert a==b

    def test_rejection(self):
        x,_=fixture()
        for peaks in [[],[100,200],[100,100,400],[100,300,1250],[1,2,3]]:
            with self.subTest(peaks=peaks):
                y,a=star_d(x,250,peaks,np.random.default_rng(4))
                assert not a['accepted']
                np.testing.assert_array_equal(y,x)

    def test_invalid_config_and_identity(self):
        x,p=fixture()
        with self.assertRaises(ValueError):
            star_d(x,250,p,np.random.default_rng(4),StarDConfig(time_strength=1))
        y,a=star_d(x,250,p,np.random.default_rng(4),StarDConfig(0,0))
        assert not a['accepted']
        np.testing.assert_array_equal(x,y)
        y,a=star_d(x,250,p,np.random.default_rng(4),StarDConfig(relative_budget=1e-15,max_attempts=1))
        assert not a['accepted'] and a['reason']=='budget_rejection'
        np.testing.assert_array_equal(x,y)

    def test_dispatch(self):
        from unittest.mock import patch
        x,p=fixture()
        for mode in ['star_d_time','star_d_amplitude','star_d_joint','star_d_adaptive']:
            with self.subTest(mode=mode),patch.object(aug,'detect_peaks',return_value=p):
                y,status=aug.augment(x,250,mode,np.random.default_rng(4),1,.30,.05)
                assert status=='accepted' and y.shape==x.shape
                y,status=aug.augment(x,250,mode,np.random.default_rng(4),0,.30,.05)
                assert status=='not_selected' and np.array_equal(x,y)


if __name__ == '__main__':
    unittest.main()
