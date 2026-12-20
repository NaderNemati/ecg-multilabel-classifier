"""Re-freeze a harmonized manifest with source-wise patient-grouped multilabel folds."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .manifest import load_manifest, split


def grouped_multilabel_folds(df, labels, seed=123, k=5, max_pairs=32):
    """Greedy rare-first assignment of whole patients within each source.

    Balance record and patient counts, positive/negative marginal counts,
    and supported positive co-occurrences. Unknown labels never count as
    negatives. Approximate, not an exact optimal assignment.
    """
    if k != 5:
        raise ValueError("The runner currently requires exactly five folds")
    if not labels or df.empty or df[["source", "patient_id"]].isna().any().any():
        raise ValueError("Need nonempty data with source, patient and labels")
    if df.patient_id.astype(str).str.strip().eq("").any():
        raise ValueError("Blank patient IDs")
    if "group_is_record" not in df or not df.group_is_record.astype(str).str.lower().isin(["false", "0"]).all():
        raise ValueError("Verified patient grouping is required; record proxies are not permitted")
    y = df[labels].to_numpy()
    if not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Expected -1/0/1 labels")
    rng = np.random.default_rng(seed)
    folds = np.full(len(df), -1, dtype=int)
    for source in sorted(df.source.unique()):
        ix = np.flatnonzero(df.source.to_numpy() == source)
        # Stable group ordering independent of input row order.
        groups, ids = np.unique(df.patient_id.iloc[ix].astype(str), return_inverse=True)
        n = len(groups)
        if n < k:
            raise ValueError(f"{source}: fewer than five patient groups; use a declared pooled source or hold out")
        a = y[ix]
        pos, neg = a == 1, a == 0
        gp = np.zeros((n, len(labels)), dtype=float)
        gn = np.zeros_like(gp)
        np.add.at(gp, ids, pos)
        np.add.at(gn, ids, neg)
        size = np.bincount(ids, minlength=n).astype(float)
        # Include supported, common pair counts (at most max_pairs per source).
        candidates = []
        for i,j in itertools.combinations(range(len(labels)), 2):
            co = pos[:,i] & pos[:,j]
            if co.sum() < k:
                continue
            gco = np.bincount(ids, weights=co, minlength=n)
            if np.count_nonzero(gco) >= k:
                candidates.append((int(co.sum()), i, j, gco))
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
        pairs = np.stack([t[3] for t in candidates[:max_pairs]], axis=1) if candidates and max_pairs else np.empty((n,0))
        blocks = [(size[:,None], 1.), (np.ones((n,1)), .5),
                  (gp, 2.), (gn, .5), (pairs, .5)]
        matrices, weights = [], []
        for b, importance in blocks:
            b = b[:,b.sum(axis=0)>0]
            if not b.shape[1]:
                continue
            matrices.append(b)
            target = b.sum(axis=0)/k
            weights.append(importance / np.maximum(target, 1.)**2 / b.shape[1])
        features = np.concatenate(matrices, axis=1)
        w = np.concatenate(weights)
        target = features.sum(axis=0)/k
        support = np.count_nonzero(gp, axis=0)
        rarity = np.min(np.where(gp>0, support[None,:], n+1), axis=1)
        # Rarest positive patient groups first, then larger groups, random ties.
        order = np.lexsort((rng.random(n), -size, rarity))
        totals = np.zeros((k, features.shape[1]))
        assigned = np.full(n, -1, dtype=int)
        for g in order:
            v = features[g]
            costs = np.sum((2*(totals-target)*v + v*v)*w, axis=1)
            choice = int(rng.choice(np.flatnonzero(np.isclose(costs, costs.min(), rtol=0, atol=1e-12))))
            totals[choice] += v
            assigned[g] = choice
        if len(set(assigned)) != k:
            raise ValueError(f"{source}: empty fold")
        folds[ix] = assigned[ids]
    if (folds < 0).any():
        raise RuntimeError("Unassigned records")
    check = df.assign(fold=folds)
    if (check.groupby(["source","patient_id"]).fold.nunique() != 1).any():
        raise RuntimeError("Patient leakage")
    return folds


def freeze(path, out, seed=123):
    source = Path(path)
    df, labels = load_manifest(source)
    df["fold"] = grouped_multilabel_folds(df, labels, seed)
    # Detect exact duplicates spanning folds (when native or resampled hashes available).
    for col in ("native_signal_sha256", "signal_sha256"):
        if col in df:
            hashes = df.loc[df[col].notna() & df[col].astype(str).str.strip().ne("")]
            if (hashes.groupby(col).fold.nunique() > 1).any():
                raise ValueError(f"Exact signal duplicates cross folds ({col}); deduplicate/group before splitting")
    for f in range(5):
        split(df, labels, "cv", f)
    report = {"method":"source-wise patient-grouped rare-first multilabel balancing v1",
              "seed":seed,"input_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "records":len(df),"labels":labels,"patient_disjoint":True,
              "publication_ready":False,
              "note":"Split audit only; does not establish label completeness, cross-source identity or clinical validity.",
              "sources":{}}
    for s, d in df.groupby("source", sort=True):
        report["sources"][str(s)] = {}
        for f, g in d.groupby("fold", sort=True):
            report["sources"][str(s)][str(f)] = {
                "records":len(g),"patients":int(g.patient_id.nunique()),
                "labels":{l:{"positive":int((g[l]==1).sum()),"negative":int((g[l]==0).sum()),
                            "unknown":int((g[l]==-1).sum())} for l in labels},
                "unsupported_in_fold":[l for l in labels if not ((g[l]==1).any() and (g[l]==0).any())]}
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    m = root/"manifest.csv"
    df.to_csv(m,index=False)
    report["manifest_sha256"] = hashlib.sha256(m.read_bytes()).hexdigest()
    (root/"labels.json").write_text(json.dumps(labels,indent=2))
    (root/"report.json").write_text(json.dumps(report,indent=2))
    print(df.groupby(["source","fold"]).size().to_string())
    print("Frozen:", m)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    freeze(a.manifest, a.out, a.seed)


if __name__ == "__main__":
    main()
