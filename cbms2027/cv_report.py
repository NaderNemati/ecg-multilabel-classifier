"""Audit five-fold runs and report fold means plus pooled held-out ranking metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .manifest import load_manifest
from .metrics import scores
from .paired import read

FOLD_METRICS = ("macro_ap","macro_auc","micro_ap","micro_auc","macro_f1",
                "macro_sensitivity","macro_specificity","macro_brier","macro_ece")
POOLED_METRICS = ("macro_ap","macro_auc","micro_ap","micro_auc","macro_brier","macro_ece")


def report_one(manifest, labels, root, name, seed):
    df, all_labels = load_manifest(manifest)
    if "fold" not in df or set(df.fold) != set(range(5)):
        raise ValueError("Expected frozen five-fold manifest")
    if not labels or len(set(labels)) != len(labels) or not set(labels).issubset(all_labels):
        raise ValueError("Invalid selected labels")
    expected_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    yy, pp, sources, records, fold_metrics, exploratory = [], [], [], [], [], []
    for f in range(5):
        path = Path(root)/name/"cv"/f"fold_{f}"/f"seed_{seed}"
        if not (path/"test_metrics.json").exists():
            return {"experiment":name,"seed":seed,"complete":False,"missing_fold":f}
        meta, part, y, p, lab = read(path)
        if (meta["manifest_sha256"] != expected_hash or meta["protocol"] != "cv" or
            meta["fold"] != f or meta["seed"] != seed or meta["smoke"] or
            list(lab) != labels or meta["labels"] != labels):
            raise ValueError(f"Incompatible run: {path}")
        d = df.loc[df.fold==f].set_index("record_id")
        if set(d.index) != set(part.record_id) or part.record_id.duplicated().any():
            raise ValueError(f"Incorrect test fold: {path}")
        d = d.loc[part.record_id]
        if (not np.array_equal(d[labels].to_numpy(),y) or
            not np.array_equal(d.source.astype(str).to_numpy(),part.source.astype(str).to_numpy()) or
            not np.array_equal(d.patient_id.astype(str).to_numpy(),part.patient_id.astype(str).to_numpy())):
            raise ValueError(f"Labels/groups changed: {path}")
        yy.append(y); pp.append(p); sources.extend(part.source.astype(str)); records.extend(part.record_id)
        fold_metrics.append(json.loads((path/"test_metrics.json").read_text()))
        exploratory.append(bool(meta.get("exploratory", True)))
    if len(records) != len(df) or len(set(records)) != len(df):
        raise ValueError("Out-of-fold recordings are not unique/complete")
    y,p,s = np.concatenate(yy), np.concatenate(pp), np.asarray(sources)
    def pooled(y,p):
        m = scores(y,p,labels)
        return {k:m[k] for k in POOLED_METRICS} | {"valid_classes":m["valid_classes"]}
    avg = {}
    for key in FOLD_METRICS:
        values = [m[key] for m in fold_metrics if m.get(key) is not None]
        avg[key] = {"mean":float(np.mean(values)) if values else None,
                    "sd":float(np.std(values,ddof=1)) if len(values)>1 else None,
                    "n_folds":len(values)}
    return {"experiment":name,"seed":seed,"complete":True,"records":len(df),
            "exploratory":any(exploratory),"manifest_sha256":expected_hash,
            "fold_valid_classes":[m["valid_classes"] for m in fold_metrics],
            "fold_summary":avg,"pooled_ranking":pooled(y,p),
            "per_source_pooled":{source:pooled(y[s==source],p[s==source]) for source in sorted(set(s))},
            "note":"Fold means and pooled rankings are distinct; thresholds fitted separately by fold. SD is not a confidence interval. Exploratory label policy remains in force."}


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--manifest",required=True)
    q.add_argument("--labels-file",required=True)
    q.add_argument("--root",required=True)
    q.add_argument("--experiments",nargs="+",required=True)
    q.add_argument("--seed",type=int,default=123)
    q.add_argument("--out",required=True)
    a=q.parse_args()
    labels=json.loads(Path(a.labels_file).read_text())
    reports=[report_one(a.manifest,labels,a.root,n,a.seed) for n in a.experiments]
    p=Path(a.out)
    if p.exists(): raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(reports,indent=2,allow_nan=False))
    rows=[]
    for r in reports:
        if not r["complete"]:
            print(r["experiment"],"missing fold",r["missing_fold"])
            continue
        row={"experiment":r["experiment"],"pooled_AP":r["pooled_ranking"]["macro_ap"],
             "pooled_AUC":r["pooled_ranking"]["macro_auc"]}
        row.update({k:v["mean"] for k,v in r["fold_summary"].items()})
        rows.append(row)
    if rows: print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f"{x:.5f}"))


if __name__=="__main__":
    main()
