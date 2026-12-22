"""Training-only sampled STAR-D engineering audit. Never reads held-out signals."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from .manifest import load_manifest, split
from .data import read_signal
from .augment import detect_peaks, resample
from src.dataloader.star_d import star_d, StarDConfig


def audit(manifest, labels_file, per_source, seed, out):
    d, _ = load_manifest(manifest)
    labels = json.loads(Path(labels_file).read_text())
    tr,va,te = split(d, labels, "cv", 0)
    assert not set(tr.record_id) & (set(va.record_id)|set(te.record_id))
    if set(tr.units) != {"mv"}:
        raise ValueError("Requires physical mV")
    configs = {"time":StarDConfig(amplitude_strength=0),
               "amplitude":StarDConfig(time_strength=0),
               "joint":StarDConfig(),
               "adaptive":StarDConfig(relative_budget=.05)}
    results={}
    for source,group in tr.groupby("source",sort=True):
        sample=group.sample(min(len(group),per_source),random_state=seed)
        counts={k:Counter() for k in configs}
        metrics={k:[] for k in configs}
        for j,row in enumerate(sample.itertuples(index=False)):
            x=resample(read_signal(row.path),row.fs,250).astype(np.float32)
            x=x[:,:4096]
            p=detect_peaks(x,250)
            for name,config in configs.items():
                y,a=star_d(x,250,p,np.random.default_rng(seed+j),config)
                counts[name][a["reason"]]+=1
                assert y.shape==x.shape and np.isfinite(y).all()
                if not a["accepted"]:
                    np.testing.assert_array_equal(x,y)
                    continue
                assert a["output_r_peaks"]==p.tolist()
                assert a["min_grid_step"]>0
                for lo,hi in a["protected_intervals"]:
                    np.testing.assert_array_equal(x[:,lo:hi+1],y[:,lo:hi+1])
                # Linear constraint residual may be nonzero in real inputs.
                # Shared interpolation + gain must not amplify its infinity norm
                # by more than max gain, apart from rounding tolerance.
                def residual(z):
                    z=z.astype(float)
                    i,ii=z[0],z[1]
                    return np.stack((z[2]-ii+i,z[3]+(i+ii)/2,
                                     z[4]-i+ii/2,z[5]-ii+i/2))
                old=np.max(np.abs(residual(x)))
                new=np.max(np.abs(residual(y)))
                tol=1e-6*max(1.,float(np.max(np.abs(x))))
                assert new <= old*np.exp(config.amplitude_strength)+tol
                metrics[name].append([a["relative_peak_change"],a["max_displacement_samples"],
                                      a["max_gain_deviation"],a["strength_scale"]])
        results[str(source)]={}
        for name,config in configs.items():
            m=np.asarray(metrics[name]).reshape(-1,4)
            results[str(source)][name]=dict(n=len(sample),counts=dict(counts[name]),
                accepted_fraction=counts[name]["accepted"]/len(sample),
                median=None if not len(m) else np.median(m,axis=0).tolist(),
                maximum=None if not len(m) else m.max(axis=0).tolist())
        print(source, {k:dict(v) for k,v in counts.items()},flush=True)
    report=dict(fold=0,split="train",seed=seed,manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                metric_order=["relative_peak_change","max_displacement_samples","max_gain_deviation","strength_scale"],
                sources=results,clinical_validation=False,
                note="R-centred guards only; no verified delineation. Audits sampled training inputs, not classifier performance.")
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True)
    p.add_argument("--labels-file",required=True)
    p.add_argument("--per-source",type=int,default=200)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.per_source<1: p.error("--per-source must be positive")
    audit(a.manifest,a.labels_file,a.per_source,a.seed,a.out)
