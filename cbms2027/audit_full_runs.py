"""Read-only integrity audit of reconstructed-cohort CV artifacts; optional GPU replay.

No training, relabeling, or modification of existing outputs. A successful audit
does not establish patient independence for unknown identities or clinical validity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .manifest import load_manifest, split
from .metrics import scores, sigmoid, fit_thresholds
from .prepare_signals import digest, validate

EXPERIMENTS = {
    "E0_baseline": ("minmax", "none"), "E1_triangle": ("minmax", "triangle"),
    "E2_star": ("minmax", "star"), "E5_star_pc": ("minmax", "star_pc"),
    "E10_physical_baseline": ("none", "none"), "E11_physical_triangle": ("none", "triangle"),
    "E12_physical_star": ("none", "star"), "E8_physical": ("none", "star_pc"),
}
KEYS = ["macro_ap", "macro_auc", "macro_f1", "macro_sensitivity",
        "macro_specificity", "macro_brier", "macro_ece", "micro_ap",
        "micro_auc", "micro_brier", "micro_ece"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def check_partition(path, expected, labels):
    cols = ["record_id", "source", "patient_id"] + labels
    actual = pd.read_csv(path, dtype={k: str for k in cols[:3]})
    require(list(actual.columns) == cols, f"Unexpected CSV schema: {path}")
    require(actual[cols[:3]].equals(expected[cols[:3]].reset_index(drop=True).astype(str)),
            f"Record/source/patient ordering mismatch: {path}")
    require(np.array_equal(actual[labels].to_numpy(), expected[labels].to_numpy()),
            f"Target mismatch: {path}")


# Reductions of float32 probabilities can differ across CPU/GPU hosts and
# NumPy builds. Only calibration metrics receive a float32-scale tolerance.
# Ranking, thresholded metrics, and integer support counts remain strict.
METRIC_ATOL = 1e-10
CALIBRATION_ATOL = 1e-7


def metric_tolerance(key):
    if key in {"positive", "negative", "unknown"}:
        return 0.0
    if key in {"brier", "ece"} or key.endswith(("_brier", "_ece")):
        return CALIBRATION_ATOL
    return METRIC_ATOL


def compare_metrics(expected, actual, prefix="metrics"):
    def compare(key, x, y, context):
        atol = metric_tolerance(key)
        require((x is None and y is None) or
                (x is not None and y is not None and np.isfinite(x) and
                 np.isfinite(y) and np.isclose(x, y, atol=atol, rtol=0)),
                f"{context}: {key} differs ({x}, {y}; atol={atol})")

    for key in KEYS:
        compare(key, expected[key], actual[key], prefix)
    require(expected["valid_classes"] == actual["valid_classes"], f"{prefix}: classes differ")
    require(set(expected["per_class"]) == set(actual["per_class"]),
            f"{prefix}: per-class label schema differs")
    for code, row in expected["per_class"].items():
        require(set(row) == set(actual["per_class"][code]),
                f"{prefix}: class {code} metric schema differs")
        for key, x in row.items():
            compare(key, x, actual["per_class"][code][key], f"{prefix}: class {code}")


def audit_run(root, name, fold, seed, manifest_hash, df, labels):
    p = root / name / "cv" / f"fold_{fold}" / f"seed_{seed}"
    meta = read_json(p / "run.json")
    config = meta["config"]
    require(meta["manifest_sha256"] == manifest_hash and meta["labels"] == labels
            and meta["protocol"] == "cv" and meta["fold"] == fold
            and meta["seed"] == seed and not meta["smoke"], f"Wrong run identity: {p}")
    require((config["normalization"], config["augmentation"]) == EXPERIMENTS[name]
            and config["loss"] == "bce", f"Wrong experiment configuration: {p}")
    tr, va, te = split(df, labels, "cv", fold)
    for role, part in zip(("train", "val", "test"), (tr, va, te)):
        check_partition(p / f"{role}_records.csv", part, labels)
    require(meta["counts"] == [len(tr), len(va), len(te)] and
            meta["test_sources"] == sorted(te.source.unique()), f"Run counts/source mismatch: {p}")
    for h in ("native_signal_sha256", "signal_sha256"):
        groups = [set(d[h]) for d in (tr, va, te)]
        require(not any(groups[i] & groups[j] for i in range(3) for j in range(i)),
                f"Signal overlap: {p}: {h}")
    with np.load(p / "test_predictions.npz", allow_pickle=False) as d:
        y, z, lab, ids = [d[k] for k in ("y", "logits", "labels", "records")]
    require(np.array_equal(ids, te.record_id.to_numpy(dtype=str)) and list(lab) == labels
            and np.array_equal(y, te[labels].to_numpy()) and y.shape == z.shape
            and np.isfinite(z).all(), f"Prediction alignment / finite logits: {p}")
    stored = read_json(p / "test_metrics.json")
    require(set(stored["thresholds"]) == set(labels), f"Threshold schema: {p}")
    thresholds = np.array([stored["thresholds"][c] for c in labels])
    require(np.isfinite(thresholds).all() and np.all((0 <= thresholds) & (thresholds <= 1)),
            f"Invalid thresholds: {p}")
    recomputed = scores(y, sigmoid(z), labels, thresholds)
    compare_metrics(recomputed, stored, str(p))
    for source in sorted(te.source.unique()):
        m = te.source.to_numpy() == source
        compare_metrics(scores(y[m], sigmoid(z[m]), labels, thresholds),
                        stored["per_source"][source], f"{p}: {source}")
    history = read_json(p / "history.json")
    require(history and all(np.isfinite(h["val_macro_ap"]) for h in history)
            and all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_loss"]) for h in history),
            f"Missing or nonfinite history: {p}")
    best = max(history, key=lambda h: h["val_macro_ap"])
    require(best["epoch"] == stored["best_epoch"], f"Incorrect validation selection: {p}")
    require((p / "best.pt").is_file() and (p / "best.pt").stat().st_size > 0,
            f"Missing checkpoint: {p}")
    aug = {}
    for h in history:
        for k, v in h["augmentation"].items():
            aug[k] = aug.get(k, 0) + v
        require(sum(h["augmentation"].values()) == len(tr), f"Augmentation accounting: {p}")
    return {"experiment": name, "fold": fold, "seed": seed, "config": config,
            "partition_sizes": meta["counts"], "epochs": len(history), "best_epoch": best["epoch"],
            "best_val_ap": best["val_macro_ap"], "train_augmentation": aug,
            "prediction_sha256": sha(p / "test_predictions.npz"),
            "metrics": {k: recomputed[k] for k in KEYS}}, y, z


def audit_signals(df, per_dataset, seed):
    results = {}
    for dataset, group in df.groupby("dataset"):
        sample = group if per_dataset == -1 else group.sample(min(per_dataset, len(group)), random_state=seed)
        for r in sample.itertuples(index=False):
            x = np.load(r.path, allow_pickle=False)
            validate(x)
            require(x.dtype == np.float32 and x.shape == (12, int(r.n_samples))
                    and r.fs == 250 and r.units == "mv", f"Bad prepared array: {r.record_id}")
            require(digest(x, r.fs) == r.signal_sha256, f"Digest mismatch: {r.record_id}")
            require(np.isclose(np.abs(x).max(), r.max_abs_mv, rtol=1e-6, atol=1e-6),
                    f"Inventory amplitude mismatch: {r.record_id}")
        results[dataset] = {"checked": len(sample), "total": len(group),
                            "above_20_mv": int((group.max_abs_mv > 20).sum()),
                            "above_100_mv": int((group.max_abs_mv > 100).sum()),
                            "max_abs_mv": float(group.max_abs_mv.max()),
                            "duration_seconds": (group.n_samples / group.fs).describe().to_dict()}
    return results


def replay(root, name, fold, seed, manifest_hash, df, labels, workers):
    from .train import Model, make_loader, epoch, seed_all
    import torch
    require(torch.cuda.is_available(), "GPU checkpoint replay requires CUDA")
    p = root / name / "cv" / f"fold_{fold}" / f"seed_{seed}"
    report, y, z = audit_run(root, name, fold, seed, manifest_hash, df, labels)
    c = dict(report["config"])
    c["workers"] = workers
    seed_all(seed)
    device = torch.device("cuda")
    amp = c["bf16"] and torch.cuda.is_bf16_supported()
    _, va, te = split(df, labels, "cv", fold)
    model = Model(len(labels), c).to(device)
    ck = torch.load(p / "best.pt", map_location=device, weights_only=True)
    require(ck["labels"] == labels and ck["epoch"] == report["best_epoch"], "Checkpoint label/epoch mismatch")
    model.load_state_dict(ck["model"], strict=True)
    # BCE E0--E12 uses no class-weight vector.
    _, yv, zv, a = epoch(model, make_loader(va, labels, c, False, seed+1, device),
                         None, device, c["loss"], None, amp)
    _, yt, zt, b = epoch(model, make_loader(te, labels, c, False, seed+2, device),
                         None, device, c["loss"], None, amp)
    require(a == {"not_selected":len(va)} and b == {"not_selected":len(te)}, "Evaluation augmentation detected")
    require(np.array_equal(y, yt) and np.array_equal(yv, va[labels].to_numpy()), "Replay target mismatch")
    t = fit_thresholds(yv, sigmoid(zv))
    m = scores(yt, sigmoid(zt), labels, t)
    saved = read_json(p / "test_metrics.json")
    old_t = [saved["thresholds"][code] for code in labels]
    delta = {k: float(m[k] - saved[k]) for k in KEYS if m[k] is not None}
    result = {"experiment":name, "fold":fold, "seed":seed, "best_epoch":ck["epoch"],
              "checkpoint_sha256":sha(p/"best.pt"),
              "bitwise_identical_logits":bool(np.array_equal(z, zt)),
              "max_abs_logit_difference":float(np.max(np.abs(z-zt))),
              "mean_abs_logit_difference":float(np.mean(np.abs(z-zt))),
              "thresholds_identical":bool(np.array_equal(t,old_t)),
              "replayed_val_ap":scores(yv,sigmoid(zv),labels)["macro_ap"],
              "saved_val_ap":report["best_val_ap"], "metric_deltas":delta,
              "replay_macro_ap":m["macro_ap"], "replay_macro_auc":m["macro_auc"],
              "ranking_metrics_within_0_001":all(abs(delta[k])<=.001 for k in ("macro_ap","macro_auc","micro_ap","micro_auc")),
              "note":"BF16/hardware can cause numerical drift. Inspect deltas and thresholds; ranking tolerance is an audit flag, not proof of equivalence."}
    return result


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--manifest",type=Path,required=True)
    q.add_argument("--labels-file",type=Path,required=True)
    q.add_argument("--root",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    q.add_argument("--seed",type=int,default=123)
    q.add_argument("--signals-per-dataset",type=int,default=64,help="Use -1 for all arrays, 0 for none")
    q.add_argument("--replay",action="store_true",help="GPU inference only; no training")
    q.add_argument("--experiments",nargs="+",choices=list(EXPERIMENTS),default=list(EXPERIMENTS))
    q.add_argument("--folds",nargs="+",type=int,choices=range(5),default=list(range(5)))
    q.add_argument("--workers",type=int,default=8)
    a=q.parse_args()
    require(not a.out.exists(), f"Output exists: {a.out}")
    require(a.signals_per_dataset >= -1, "Invalid sample count")
    df,_=load_manifest(a.manifest)
    labels=read_json(a.labels_file)
    require(len(df)==103438 and len(labels)==17 and set(df.fold)==set(range(5)), "Unexpected cohort")
    require(np.isin(df[labels].to_numpy(),[0,1]).all(), "Unexpected nonbinary legacy labels")
    manifest_hash=sha(a.manifest)
    report=read_json(a.manifest.parent/"report.json")
    require(manifest_hash==report["manifest_sha256"], "Frozen manifest hash mismatch")
    crossings={k:int(df.groupby(k).fold.nunique().gt(1).sum())
               for k in ("native_signal_sha256","signal_sha256")}
    crossings["source_patient"]=int(df.groupby(["source","patient_id"]).fold.nunique().gt(1).sum())
    require(not any(crossings.values()), "Cross-fold groups detected")
    result={"manifest_sha256":manifest_hash,"records":len(df),"labels":labels,
            "cross_fold_group_counts":crossings,
            "unknown_identity_records":int(df.group_is_record.astype(str).str.lower().isin(["true","1"]).sum()),
            "mode":"checkpoint_replay" if a.replay else "saved_artifact_audit","runs":[],
            "metric_comparison_tolerances":{"calibration_absolute":CALIBRATION_ATOL,
                "other_metrics_absolute":METRIC_ATOL,"counts_absolute":0,"relative":0}}
    if not a.replay:
        result["signals"]=audit_signals(df,a.signals_per_dataset,a.seed) if a.signals_per_dataset else {}
    configs={}
    for name in a.experiments:
        yy,zz=[],[]
        for f in a.folds:
            if a.replay:
                row=replay(a.root,name,f,a.seed,manifest_hash,df,labels,a.workers)
            else:
                row,y,z=audit_run(a.root,name,f,a.seed,manifest_hash,df,labels)
                require(name not in configs or configs[name]==row["config"], f"Config differs across {name} folds")
                configs[name]=row["config"]
                yy.append(y);zz.append(z)
            result["runs"].append(row)
            print(name,f,"replay" if a.replay else "artifact checks", "completed",flush=True)
        if not a.replay and set(a.folds)==set(range(5)) and len(a.folds)==5:
            m=scores(np.concatenate(yy),sigmoid(np.concatenate(zz)),labels)
            result.setdefault("pooled",{})[name]={k:m[k] for k in ("macro_ap","macro_auc","micro_ap","micro_auc")}
    if not a.replay:
        # All eight configurations should differ only in the two designated factors.
        controls=[{k:v for k,v in c.items() if k not in ("normalization","augmentation")} for c in configs.values()]
        require(all(c==controls[0] for c in controls), "Confounded matched configuration comparison")
    result["limitations"]=["Unknown identities", "No near-duplicate search", "Retrospective label construction",
                           "No independent source evaluation", "One training seed; no shuffled-label training control"]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f: json.dump(result,f,indent=2,allow_nan=False)
    print("Audit report:",a.out,flush=True)


if __name__=="__main__":
    main()
