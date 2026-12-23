import numpy as np
from cbms2027.benchmark_augment import MODES,GRIDS,perturb,relative_l2
from cbms2027.augment import augment
from cbms2027.augmentation_benchmark import weighted_median

def test_operator_shape_identity_determinism():
    t=np.linspace(0,1,2500)
    x=np.stack([(i+1)*np.sin(2*np.pi*7*t) for i in range(12)]).astype(np.float32)
    for mode in MODES:
        s=max(GRIDS[mode])
        y=perturb(x,mode,s,np.random.default_rng(42))
        assert y.shape==x.shape and y.dtype==x.dtype and np.isfinite(y).all()
        assert np.array_equal(y,perturb(x,mode,s,np.random.default_rng(42)))
        assert np.array_equal(x,perturb(x,mode,0,np.random.default_rng(42)))
        assert not np.array_equal(x,y)
        assert relative_l2(x,y)>0
        # Except independent noise, linear lead relations are preserved.
        if mode!="bench_noise":
            assert np.allclose(y[1],2*y[0],atol=1e-5)
        z,status=augment(x,250,mode,np.random.default_rng(42),0)
        assert status=="not_selected" and np.array_equal(z,x)
        z,status=augment(x,250,mode,np.random.default_rng(42),1,
                         s if MODES[mode]=="time" else .08,
                         s if MODES[mode]=="amplitude" else .03)
        assert status=="accepted" and z.shape==x.shape

def test_weighted_median():
    assert weighted_median([3,1,2],[1,10,1])==1
    assert weighted_median([3,1,2],[1,1,10])==2

def test_short_and_invalid():
    x=np.ones((12,2),np.float32)
    for mode in MODES:
        assert perturb(x,mode,max(GRIDS[mode]),np.random.default_rng(2)).shape==x.shape
    try:
        perturb(x,"bench_sine",.2,np.random.default_rng(2))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid warp accepted")

def test_calibration_only_reads_training(tmp_path):
    import pandas as pd
    from unittest.mock import patch
    from cbms2027 import augmentation_benchmark as b
    rows=pd.DataFrame({"record_id":[str(j) for j in range(10)],
                       "fold":np.repeat(range(5),2),
                       "source":["a","b"]*5,
                       "path":[str(j) for j in range(10)],"fs":250})
    x=np.stack([(j+1)*np.sin(np.linspace(0,20,90)) for j in range(12)]).astype(np.float32)
    seen=[]
    def read(path):
        seen.append(path);return x
    cfg={"fs":250,"samples":80,"augmentation":"star","normalization":"none","probability":.5,
         "time_strength":.08,"amplitude_strength":.03}
    parts=(rows[rows.fold>=2],rows[rows.fold==1],rows[rows.fold==0])
    with patch.object(b,"reference_config",return_value=cfg),patch.object(b,"split",return_value=parts),\
         patch.object(b,"read_signal",side_effect=read),patch.object(b,"detect_peaks",return_value=np.array([5,25,55])),\
         patch.object(b,"original_star",side_effect=lambda x,p,r:(x*1.1,True)):
        report=b.calibrate_fold(rows,[],tmp_path,"x",0,tmp_path,2)
    assert set(seen)<=set(parts[0].path)
    assert report["train_folds"]==[2,3,4]
    assert len(report["configs"])==7
    assert sum(v["selected"] for v in report["grid"])==7
    assert abs(report["target_median_relative_l2"]-.1)<1e-6
