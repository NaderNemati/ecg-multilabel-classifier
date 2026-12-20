"""Paired source-stratified patient bootstrap of macro AP deltas for matched runs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .metrics import sigmoid

def read(run):
    meta=json.loads((run/"run.json").read_text())
    df=pd.read_csv(run/"test_records.csv",dtype={"record_id":str,"patient_id":str})
    with np.load(run/"test_predictions.npz",allow_pickle=False) as p:
        y,z,labels,records=[p[k] for k in ("y","logits","labels","records")]
    if not np.array_equal(df.record_id.to_numpy(dtype=str),records):
        raise ValueError("Record ordering mismatch")
    return meta,df,y,sigmoid(z),labels

def bootstrap(a,b,iterations=1000,seed=123):
    ma,da,ya,pa,la=read(a)
    mb,db,yb,pb,lb=read(b)
    for k in ("manifest_sha256","protocol","fold","seed","labels"):
        if ma[k]!=mb[k]: raise ValueError(f"Unmatched runs: {k}")
    if not da.equals(db) or not np.array_equal(ya,yb) or not np.array_equal(la,lb):
        raise ValueError("Test cohort mismatch")
    if ma["smoke"] or mb["smoke"] or ma.get("exploratory",True) or mb.get("exploratory",True):
        raise ValueError("Publication bootstrap requires non-exploratory patient-grouped full runs")
    valid=[i for i in range(ya.shape[1]) if set(ya[:,i]) >= {0,1}]
    if not valid: raise ValueError("No evaluable labels")
    groups=[]
    for _,d in da.groupby("source"):
        ids=[g.index.to_numpy() for _,g in d.groupby("patient_id")]
        groups.append(ids)
    def delta(ix):
        vals=[]
        for i in valid:
            ix2=ix[ya[ix,i]>=0]
            y=ya[ix2,i]
            if np.unique(y).size!=2: return None
            vals.append(average_precision_score(y,pb[ix2,i])-average_precision_score(y,pa[ix2,i]))
        return float(np.mean(vals))
    rng=np.random.default_rng(seed)
    point=delta(np.arange(len(da)))
    draws=[]
    for _ in range(iterations):
        ix=np.concatenate([ids[j] for ids in groups for j in rng.integers(0,len(ids),size=len(ids))])
        v=delta(ix)
        if v is not None: draws.append(v)
    if not draws: raise ValueError("No valid bootstrap replicates")
    return dict(delta_macro_ap=point,ci95=np.quantile(draws,[.025,.975]).tolist(),
                valid_replicates=len(draws),requested_replicates=iterations,
                evaluable_labels=la[valid].tolist(),warning="Conditional on evaluable bootstrap draws; report discarded fraction and seed variability.")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--iterations",type=int,default=1000)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=bootstrap(a.baseline,a.candidate,a.iterations)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
