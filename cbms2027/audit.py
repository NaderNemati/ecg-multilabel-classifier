"""Nonclinical signal/augmentation audit on a sample of manifest records."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .manifest import load_manifest
from .data import read_signal
from .augment import detect_peaks, resample, original_star
from src.dataloader.star_pc import star_pc, StarPCConfig

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--per-source",type=int,default=30)
    p.add_argument("--seed",type=int,default=123)
    a=p.parse_args()
    df,_=load_manifest(a.manifest)
    rng=np.random.default_rng(a.seed)
    report={}
    for source,d in df.groupby("source"):
        counts=Counter(); samples=[]
        for row in d.sample(min(a.per_source,len(d)),random_state=a.seed).itertuples():
            try:
                x=resample(read_signal(row.path),row.fs,250).astype(np.float32)
                if x.shape[1]>4096: x=x[:,:4096]
                peaks=detect_peaks(x,250)
                counts["valid_signal"]+=1
                y,info=star_pc(x,250,peaks,rng)
                counts["star_pc_"+info["reason"] if not info["accepted"] else "star_pc_accepted"]+=1
                if info["accepted"]:
                    q=np.asarray(info["output_r_peaks"])
                    g=info["qrs_guard_samples"]
                    err=max(float(np.max(np.abs(y[:,j-g:j+g+1]-x[:,i-g:i+g+1]))) for i,j in zip(peaks,q))
                    samples.append({"protected_window_max_abs_error":err,
                                    "rr_change":info["max_rr_relative_change"],
                                    "rr_ratio_change":info["max_rr_ratio_change"],
                                    "gain_deviation":info["max_gain_deviation"]})
                z,ok=original_star(x,peaks,rng)
                counts["star_accepted" if ok else "star_rejected"]+=1
                if z.shape!=x.shape or y.shape!=x.shape: raise ValueError("Shape mismatch")
            except Exception as exc:
                counts["signal_or_transform_error"]+=1
                print(f"{row.record_id}: {type(exc).__name__}: {exc}")
        report[str(source)]={"counts":dict(counts),"accepted_star_pc":samples}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps({s:v["counts"] for s,v in report.items()},indent=2))
    if any(v["counts"].get("signal_or_transform_error",0) for v in report.values()):
        raise SystemExit(1)
if __name__=="__main__": main()
