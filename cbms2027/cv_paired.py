"""Exploratory paired patient-bootstrap of matched five-fold out-of-fold predictions.

Intervals are conditional on fixed fitted models, split, label policy and seed.
They do not account for retraining uncertainty or multiple model comparisons.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .manifest import load_manifest
from .cv_report import report_one
from .paired import read

CONTRASTS = [
    ("E0_baseline", "E10_physical_baseline"),
    ("E1_triangle", "E11_physical_triangle"),
    ("E2_star", "E12_physical_star"),
    ("E5_star_pc", "E8_physical"),
    ("E10_physical_baseline", "E12_physical_star"),
    ("E10_physical_baseline", "E8_physical"),
    ("E12_physical_star", "E13_physical_star_classaware"),
    ("E8_physical", "E14_physical_star_pc_v2"),
    ("E14_physical_star_pc_v2", "E15_physical_star_pc_v2_classaware"),
    ("E11_physical_triangle", "E15_physical_star_pc_v2_classaware"),
    ("E10_physical_baseline", "E15_physical_star_pc_v2_classaware"),
]


def ap_plan(y, p, groups):
    known = np.flatnonzero(y >= 0)
    order = known[np.argsort(-p[known], kind="stable")]
    score = p[order]
    ends = np.flatnonzero(np.r_[score[1:] != score[:-1], True])
    return groups[order], (y[order] == 1), ends


def weighted_ap(plan, group_weights):
    g, positive, ends = plan
    w = group_weights[g]
    total = np.cumsum(w, dtype=float)[ends]
    tp = np.cumsum(w * positive, dtype=float)[ends]
    if tp[-1] <= 0 or total[-1] <= tp[-1]:
        return None
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    return float(np.sum(np.diff(np.r_[0., tp]) * precision) / tp[-1])


def patient_groups(df):
    if ("group_is_record" not in df or not df.group_is_record.astype(str).str.lower().isin(["false","0"]).all()
            or df.patient_id.isna().any() or df.patient_id.astype(str).str.strip().eq("").any()):
        raise ValueError("Verified patient identities required")
    if (df.groupby(["source","patient_id"]).fold.nunique() != 1).any():
        raise ValueError("Patient leakage between folds")
    groups, keys = pd.factorize(pd.MultiIndex.from_frame(df[["source","fold","patient_id"]]), sort=True)
    strata = {}
    for i, (source, fold, _) in enumerate(keys):
        strata.setdefault((source,fold), []).append(i)
    return groups, [np.asarray(v, dtype=int) for v in strata.values()]


def load_oof(manifest, labels, root, name, seed, df, allow_exploratory):
    r = report_one(manifest, labels, root, name, seed)
    if not r["complete"]:
        raise ValueError(f"Incomplete CV run: {name}")
    if r["exploratory"] and not allow_exploratory:
        raise ValueError("Exploratory runs require --allow-exploratory")
    p = np.full((len(df),len(labels)), np.nan, dtype=float)
    index = pd.Index(df.record_id)
    for f in range(5):
        path = root / name / "cv" / f"fold_{f}" / f"seed_{seed}"
        _, part, _, prob, _ = read(path)
        indices = index.get_indexer(part.record_id)
        if (indices < 0).any() or np.isfinite(p[indices]).any():
            raise ValueError("Missing or repeated OOF predictions")
        p[indices] = prob
    if not np.isfinite(p).all():
        raise ValueError("Incomplete/nonfinite OOF predictions")
    return p,r


def run(manifest, labels_file, root, output, iterations=1000, seed=123,
        bootstrap_seed=2027, allow_exploratory=False, contrasts=CONTRASTS):
    manifest, labels_file, root, output = map(Path,(manifest,labels_file,root,output))
    if output.exists():
        raise FileExistsError(output)
    if iterations < 1:
        raise ValueError("iterations must be positive")
    df,_ = load_manifest(manifest)
    labels = json.loads(labels_file.read_text())
    y = df[labels].to_numpy()
    groups, strata = patient_groups(df)
    n_groups = sum(map(len,strata))
    valid = [i for i in range(y.shape[1]) if set(y[:,i]) >= {0,1}]
    if not valid:
        raise ValueError("No class has both known positives and known negatives")
    names = sorted({name for pair in contrasts for name in pair})
    plans, reports = {}, {}
    for name in names:
        p,r = load_oof(manifest,labels,root,name,seed,df,allow_exploratory)
        plans[name] = [ap_plan(y[:,i],p[:,i],groups) for i in valid]
        reports[name] = r
    def macro(name, weights):
        values = [weighted_ap(plan,weights) for plan in plans[name]]
        if any(v is None for v in values):
            return None
        return float(np.mean(values))
    point = {name:macro(name,np.ones(n_groups,dtype=int)) for name in names}
    for name in names:
        if not np.isclose(point[name],reports[name]["pooled_ranking"]["macro_ap"],rtol=0,atol=1e-8):
            raise ValueError(f"AP implementation differs from CV report: {name}")
    rng = np.random.default_rng(bootstrap_seed)
    draws = []
    for i in range(iterations):
        weights = np.zeros(n_groups,dtype=int)
        for stratum in strata:
            n = len(stratum)
            weights[stratum] = np.bincount(rng.integers(n,size=n),minlength=n)
        values = {name:macro(name,weights) for name in names}
        if all(v is not None for v in values.values()):
            draws.append([values[b]-values[a] for a,b in contrasts])
        if (i+1)%100==0 or i+1==iterations:
            print(f"{i+1}/{iterations} paired replicates, valid={len(draws)}",flush=True)
    if not draws:
        raise ValueError("No valid bootstrap draws")
    d = np.asarray(draws)
    results = []
    for j,(a,b) in enumerate(contrasts):
        results.append({"baseline":a,"candidate":b,
                        "delta_pooled_macro_ap":point[b]-point[a],
                        "ci95_percentile":np.quantile(d[:,j],[.025,.975]).tolist(),
                        "delta_mean_fold_macro_ap":reports[b]["fold_summary"]["macro_ap"]["mean"]-reports[a]["fold_summary"]["macro_ap"]["mean"]})
    data = {"exploratory":any(r["exploratory"] for r in reports.values()),
            "manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "training_seed":seed,"bootstrap_seed":bootstrap_seed,
            "records":len(df),"patient_groups":n_groups,"labels":[labels[i] for i in valid],
            "requested_replicates":iterations,"valid_replicates":len(draws),
            "contrasts":results,
            "warning":"Descriptive percentile intervals conditional on fixed trained models, folds, seed and label policy; not retraining uncertainty. Multiple exploratory contrasts, no multiplicity correction; not confirmatory significance tests."}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    print(f"{'Baseline':40s} {'Candidate':40s} {'Delta pp':>10s} {'95% interval pp':>23s}")
    for r in results:
        lo,hi=r["ci95_percentile"]
        print(f"{r['baseline']:40s} {r['candidate']:40s} {100*r['delta_pooled_macro_ap']:+10.3f} [{100*lo:+8.3f}, {100*hi:+8.3f}]")
    return data


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--manifest",required=True)
    q.add_argument("--labels-file",required=True)
    q.add_argument("--root",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--iterations",type=int,default=1000)
    q.add_argument("--seed",type=int,default=123)
    q.add_argument("--bootstrap-seed",type=int,default=2027)
    q.add_argument("--allow-exploratory",action="store_true")
    a=q.parse_args()
    run(a.manifest,a.labels_file,a.root,a.out,a.iterations,a.seed,a.bootstrap_seed,a.allow_exploratory)


if __name__=="__main__":
    main()
