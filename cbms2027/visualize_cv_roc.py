"""Generate manuscript Figure 9 from audited held-out CV predictions only."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

from .paired import read
from .roc_layout import plot_paired_roc


def plot_roc(panels, labels, out):
    """Five fold ROC panels plus pooled OOF; macro curve is classwise mean."""
    rows, rendered = [], {}
    for name, y, p in panels:
        curves, aucs, aps = [], [], []
        for j, code in enumerate(labels):
            known = y[:, j] >= 0
            t, s = y[known, j], p[known, j]
            if np.unique(t).size != 2:
                raise ValueError(f"{name}: class {code} lacks positives or negatives")
            fpr, tpr, _ = roc_curve(t, s)
            a, ap = roc_auc_score(t, s), average_precision_score(t, s)
            curves.append((fpr, tpr)); aucs.append(a); aps.append(ap)
            rows.append(dict(panel=name, label=code, records=len(y),
                             positive=int((t == 1).sum()), negative=int((t == 0).sum()),
                             auroc=float(a), ap=float(ap)))
        # Retain both endpoints of vertical ROC segments for an exact
        # piecewise-linear classwise average rather than averaging AUCs as coordinates.
        grid = np.unique(np.concatenate([fpr for fpr, _ in curves]))
        lo, hi = [], []
        for fpr, tpr in curves:
            unique, first, count = np.unique(fpr, return_index=True, return_counts=True)
            left, right = tpr[first], tpr[first + count - 1]
            idx = np.searchsorted(unique, grid, side="left")
            exact = (idx < len(unique)) & (unique[np.minimum(idx, len(unique)-1)] == grid)
            k = np.clip(idx, 1, len(unique)-1)
            frac = (grid - unique[k-1]) / (unique[k] - unique[k-1])
            v = right[k-1] + frac * (left[k] - right[k-1])
            lo.append(np.where(exact, left[np.minimum(idx, len(unique)-1)], v))
            hi.append(np.where(exact, right[np.minimum(idx, len(unique)-1)], v))
        macro_x = np.repeat(grid, 2)
        macro_y = np.column_stack((np.mean(lo, axis=0), np.mean(hi, axis=0))).ravel()
        known = y >= 0
        mf, mt, _ = roc_curve(y[known], p[known])
        micro_auc = roc_auc_score(y[known], p[known])
        macro_auc = float(np.mean(aucs))
        micro_ap = average_precision_score(y[known], p[known])
        macro_ap = float(np.mean(aps))
        # Verify the curve area is the arithmetic mean of class AUROCs.
        if abs(np.sum(np.diff(macro_x) * (macro_y[1:] + macro_y[:-1]) / 2) - macro_auc) > 1e-10:
            raise ValueError(f"{name}: macro curve area mismatch")
        rendered[name] = dict(paths=curves+[(macro_x,macro_y),(mf,mt)],
                              auc=np.r_[aucs,macro_auc,micro_auc])
        for label, a, ap in [("macro", macro_auc, macro_ap), ("micro", micro_auc, micro_ap)]:
            rows.append(dict(panel=name, label=label, records=len(y), positive=None,
                             negative=None, auroc=float(a), ap=float(ap)))
    plot_paired_roc(rendered,labels,out)
    # Store aggregate empirical coordinates; no per-record data are exported.
    np.savez_compressed(out/"figure9_empirical_curves.npz",
        labels=np.array([*labels,"macro","micro"]), **{
            f"{name}_{j}_{axis}":v for name,row in rendered.items()
            for j,path in enumerate(row["paths"]) for axis,v in zip(("fpr","tpr"),path)})
    pd.DataFrame(rows).to_csv(out / "figure9_metrics.csv", index=False)
    return rows


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--manifest", type=Path, required=True)
    q.add_argument("--labels-file", type=Path, required=True)
    q.add_argument("--root", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--experiment", default="E12_physical_star")
    q.add_argument("--seed", type=int, default=123)
    a = q.parse_args()
    labels = json.loads(a.labels_file.read_text())
    df = pd.read_csv(a.manifest, dtype={"record_id": str, "patient_id": str}, low_memory=False)
    if len(df) != 103438 or len(labels) != 17 or len(set(labels)) != 17:
        raise ValueError("This figure requires the reconstructed 103,438-record, 17-label cohort")
    if not df.record_id.is_unique or set(df.fold) != set(range(5)):
        raise ValueError("Invalid frozen manifest")
    manifest_hash = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    panels, file_hashes, ids = [], {}, []
    for fold in range(5):
        path = a.root / a.experiment / "cv" / f"fold_{fold}" / f"seed_{a.seed}"
        meta, part, y, p, lab = read(path)
        if (meta["manifest_sha256"] != manifest_hash or meta["protocol"] != "cv" or
                meta["fold"] != fold or meta["seed"] != a.seed or meta["smoke"] or
                list(lab) != labels or meta["labels"] != labels):
            raise ValueError(f"Run metadata mismatch: {path}")
        d = df.loc[df.fold == fold].set_index("record_id")
        if set(d.index) != set(part.record_id) or part.record_id.duplicated().any():
            raise ValueError(f"Test fold membership mismatch: {path}")
        d = d.loc[part.record_id]
        if (not np.array_equal(d[labels].to_numpy(), y) or
                not np.array_equal(d.source.astype(str).to_numpy(), part.source.astype(str).to_numpy()) or
                not np.array_equal(d.patient_id.astype(str).to_numpy(), part.patient_id.astype(str).to_numpy()) or
                not np.isfinite(p).all()):
            raise ValueError(f"Prediction/manifest mismatch: {path}")
        file_hashes[str(fold)] = hashlib.sha256((path / "test_predictions.npz").read_bytes()).hexdigest()
        ids.extend(part.record_id)
        panels.append((f"Fold {fold+1}", y, p))
    if len(ids) != len(df) or len(set(ids)) != len(df):
        raise ValueError("Incomplete or duplicated out-of-fold predictions")
    panels.append(("Pooled OOF", np.concatenate([r[1] for r in panels]),
                   np.concatenate([r[2] for r in panels])))
    a.out.mkdir(parents=True, exist_ok=False)
    rows = plot_roc(panels, labels, a.out)
    # Verify the generated metrics against the saved per-fold test reports.
    for f in range(5):
        m = json.loads((a.root / a.experiment / "cv" / f"fold_{f}" /
                        f"seed_{a.seed}" / "test_metrics.json").read_text())
        for r in rows:
            if r["panel"] == f"Fold {f+1}" and r["label"] in ("macro", "micro"):
                for k, suffix in (("auroc", "auc"), ("ap", "ap")):
                    if not np.isclose(r[k], m[f"{r['label']}_{suffix}"], rtol=0, atol=1e-10):
                        raise ValueError(f"Metric mismatch: {r['panel']}, {r['label']}, {k}")
    summary = [r for r in rows if r["label"] in ("macro", "micro")]
    provenance = {
        "experiment": a.experiment, "seed": a.seed, "records": len(ids),
        "unique_records": len(set(ids)), "labels": labels,
        "manifest_sha256": manifest_hash, "prediction_sha256_by_fold": file_hashes,
        "fold_numbering": "Displayed folds 1–5 correspond to stored fold indices 0–4.",
        "prediction_policy": "Only held-out predictions; pooled OOF is distinct from fold-mean.",
        "macro_curve": "Arithmetic mean of piecewise-linear class ROC curves, retaining vertical segments.",
        "metrics_verified_against_saved_fold_results": True,
        "summary": summary,
    }
    (a.out / "figure9_provenance.json").write_text(json.dumps(provenance, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Completed: {a.out}")


if __name__ == "__main__":
    main()
