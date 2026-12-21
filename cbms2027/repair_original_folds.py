"""Repair existing five-fold assignments without dropping or relabeling records.

Union known patient groups (including record proxies) with exact native and
resampled signal identities across all sources. Only components spanning folds
are moved; choose a fold by balancing source counts and source/class marginals.
This does not certify identity or near-duplicate leakage for unknown patients.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HASHES = ("native_signal_sha256", "signal_sha256")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def crossing(df, keys):
    return int(df.groupby(keys, sort=False).fold.nunique().gt(1).sum())

def stats(df, labels):
    return {
        "exact_duplicate_groups_across_folds": {h: crossing(df,h) for h in HASHES},
        "patient_group_crossings": crossing(df,["source","patient_id"]),
        "fold_counts": df.groupby(["source","fold"]).size().unstack().to_dict(),
        "class_support_by_fold": {str(k):{c:int(g[c].sum()) for c in labels}
                                  for k,g in df.groupby("fold")},
        "fold_sizes": {str(k):int(v) for k,v in df.fold.value_counts().sort_index().items()},
        "duplicate_label_conflict_groups": {
            h:int(df.loc[df[h].duplicated(keep=False)].groupby(h)[labels]
                  .nunique().gt(1).any(axis=1).sum()) for h in HASHES},
    }

def repair(df, labels, seed=123):
    d = df.sort_values("record_id",kind="stable").reset_index(drop=True).copy()
    if d.empty or d.record_id.duplicated().any() or d.path.duplicated().any():
        raise ValueError("Invalid record IDs or paths")
    if len(set(labels))!=len(labels) or not labels or not np.isin(d[labels].to_numpy(),[0,1]).all():
        raise ValueError("Expected historical binary labels")
    if set(d.fold)!=set(range(5)) or d[["source","patient_id"]].isna().any().any():
        raise ValueError("Invalid folds or grouping metadata")
    for h in HASHES:
        if not d[h].astype(str).str.fullmatch("[0-9a-f]{64}").all():
            raise ValueError(f"Missing/invalid hash: {h}")
    before = stats(d,labels)
    n=len(d)
    parent=np.arange(n,dtype=int)

    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=int(parent[i])
        return i

    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:
            parent[max(a,b)]=min(a,b)

    for keys in (["source","patient_id"], *HASHES):
        for ix in d.groupby(keys,sort=False).indices.values():
            if len(ix)>1:
                for i in ix[1:]:
                    union(int(ix[0]),int(i))
    roots=np.array([find(i) for i in range(n)],dtype=int)
    components=pd.Series(roots).groupby(roots,sort=False).indices
    old=d.fold.to_numpy(dtype=int)
    new=old.copy()
    # Source-specific record and positive-label counts, plus overall record count.
    srcs, src=np.unique(d.source.astype(str),return_inverse=True)
    y=d[labels].to_numpy(dtype=float)
    width=len(labels)+1
    features=np.zeros((n,1+len(srcs)*width),dtype=float)
    features[:,0]=1
    features[np.arange(n),1+src*width]=1
    for j in range(len(labels)):
        features[np.arange(n),2+src*width+j]=y[:,j]
    target=features.sum(axis=0)/5
    weights=1/np.maximum(target,10.)**2
    # More emphasis on source sizes than each individual label marginal.
    weights[1+np.arange(len(srcs))*width]*=4
    totals=np.stack([features[old==f].sum(axis=0) for f in range(5)])
    conflict=[]
    for ix in components.values():
        if len(set(old[ix]))>1:
            conflict.append(ix)
            for f in range(5):
                totals[f]-=features[ix[old[ix]==f]].sum(axis=0)
    rng=np.random.default_rng(seed)
    tie=rng.random(len(conflict))
    order=sorted(range(len(conflict)),key=lambda i:(-len(conflict[i]),tie[i]))
    for i in order:
        ix=conflict[i]
        v=features[ix].sum(axis=0)
        costs=np.sum((2*(totals-target)*v+v*v)*weights,axis=1)
        options=np.flatnonzero(np.isclose(costs,costs.min(),rtol=0,atol=1e-12))
        member_counts=np.bincount(old[ix],minlength=5)
        choice=int(options[np.argmax(member_counts[options])])
        new[ix]=choice
        totals[choice]+=v
    d["fold"]=new
    after=stats(d,labels)
    if any(after["exact_duplicate_groups_across_folds"].values()) or after["patient_group_crossings"]:
        raise RuntimeError("Cross-fold leakage remains")
    if set(d.fold)!=set(range(5)) or any(not ((g[labels].sum()>0)&(g[labels].sum()<len(g))).all() for _,g in d.groupby("fold")):
        raise ValueError("A fold is missing positive or negative class support")
    report={"before":before,"after":after,"components":len(components),
            "reassigned_components":len(conflict),"records_moved":int((old!=new).sum()),
            "largest_component":max(map(len,components.values())),
            "records":n,"seed":seed}
    return d,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,help="Existing reconstruction directory")
    p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=123)
    a=p.parse_args()
    inp=Path(a.input)
    out=Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    labels=json.loads((inp/"labels.json").read_text())
    original=json.loads((inp/"report.json").read_text())
    path=inp/"manifest.csv"
    if sha(path)!=original["manifest_sha256"] or labels!=original["labels"]:
        raise ValueError("Input reconstruction checksum or label schema mismatch")
    d=pd.read_csv(path,dtype={"record_id":str,"patient_id":str},low_memory=False)
    if len(d)!=original["retained"] or set(d.source.value_counts().to_dict().items())!=set(original["source_counts"].items()):
        raise ValueError("Input cohort differs from reconstruction report")
    fixed, audit=repair(d,labels,a.seed)
    if not d.sort_values("record_id").reset_index(drop=True).drop(columns="fold").equals(fixed.drop(columns="fold")):
        raise RuntimeError("Repair changed records or labels")
    out.mkdir(parents=True,exist_ok=False)
    fixed.to_csv(out/"manifest.csv",index=False)
    (out/"labels.json").write_text(json.dumps(labels,indent=2))
    report=dict(original)
    report.update(audit["after"], manifest_sha256=sha(out/"manifest.csv"),
                  parent_manifest_sha256=original["manifest_sha256"],
                  fold_repair=audit,
                  fold_policy="Repaired source-stratified five folds; exact native/resampled hashes and known source/patient groups jointly held in one fold; record proxies for unknown identities",
                  publication_ready=False,
                  note="Exact duplicates are grouped, not deleted. Conflicting duplicate labels retained for historical comparison; unknown identities, near duplicates and retrospective label imputation remain limitations.")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"records":len(fixed),"records_moved":audit["records_moved"],
                      "reassigned_components":audit["reassigned_components"],
                      "before_duplicate_crossings":audit["before"]["exact_duplicate_groups_across_folds"],
                      "after_duplicate_crossings":audit["after"]["exact_duplicate_groups_across_folds"],
                      "patient_group_crossings":audit["after"]["patient_group_crossings"],
                      "fold_sizes":audit["after"]["fold_sizes"],
                      "duplicate_label_conflict_groups":audit["after"]["duplicate_label_conflict_groups"]},indent=2))
if __name__=="__main__":
    main()
