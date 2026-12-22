"""Audit all 45 matched CV artifacts and export aggregate-only manuscript evidence.

The three seeds repeat training on the same frozen folds. SD is across seed-level
means, not a confidence interval. Pooled OOF metrics are calculated separately
for each seed, never by concatenating repeated predictions across seeds.
"""
import argparse
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

from .audit_full_runs import audit_run, read_json, require, sha
from .manifest import load_manifest
from .metrics import scores, sigmoid

SEEDS = (123, 456, 789)
MODELS = {
    "Baseline": "E10_physical_baseline",
    "Triangle": "E11_physical_triangle",
    "STAR": "E12_physical_star",
}
METRICS = ("ap", "auc", "f1", "sensitivity", "specificity", "brier", "ece")
GRID = np.linspace(0, 1, 2001)


def summarize(rows, keys, metrics):
    """First average folds within seed; then give equal weight to each seed."""
    require(not rows[list(keys) + ["seed"] + list(metrics)].isna().any().any(),
            "Missing metrics or keys")
    seed = rows.groupby([*keys, "seed"], sort=False)[list(metrics)].mean().reset_index()
    require(seed.groupby(list(keys)).seed.nunique().eq(len(SEEDS)).all(),
            "Incomplete seed comparison")
    out = seed.groupby(list(keys), sort=False)[list(metrics)].agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    return seed, out.reset_index()


def contrasts(rows, keys, metric="ap"):
    """Match seed and fold (if present) before differencing."""
    idx = [*keys, "seed"] + (["fold"] if "fold" in rows else [])
    wide = rows.pivot(index=idx, columns="method", values=metric)
    require(set(wide.columns) == set(MODELS) and not wide.isna().any().any(),
            "Unmatched comparison")
    result = []
    for comparator in ("Baseline", "Triangle"):
        d = (wide.STAR - wide[comparator]).rename("delta").reset_index()
        for key, group in (d.groupby(list(keys), sort=False) if keys else [((), d)]):
            key = key if isinstance(key, tuple) else (key,)
            s = group.groupby("seed").delta.mean()
            require(set(s.index) == set(SEEDS), "Missing matched seeds")
            result.append(dict(zip(keys, key)) | dict(
                comparator=comparator, metric=metric,
                delta_pp=100*s.mean(), seed_sd_pp=100*s.std(ddof=1),
                positive_pairs=int((group.delta>0).sum()), pairs=len(group),
                positive_seeds=int((s>0).sum()), seeds=len(s)))
    return pd.DataFrame(result)


def roc_data(y, p):
    """Display-grid ROC coordinates; scalar AUC from original scores."""
    curves, auc = [], []
    for t, s in [(y[:, j], p[:, j]) for j in range(y.shape[1])] + [(y.ravel(), p.ravel())]:
        require(np.unique(t).size == 2, "Unsupported ROC endpoint")
        fpr, tpr, _ = roc_curve(t, s)
        unique, first, count = np.unique(fpr, return_index=True, return_counts=True)
        left, right = tpr[first], tpr[first+count-1]
        idx = np.searchsorted(unique, GRID, side="left")
        exact = unique[np.minimum(idx, len(unique)-1)] == GRID
        k = np.clip(idx, 1, len(unique)-1)
        v = right[k-1] + (GRID-unique[k-1])/(unique[k]-unique[k-1])*(left[k]-right[k-1])
        curves.append(np.where(exact, right[np.minimum(idx,len(unique)-1)], v))
        auc.append(roc_auc_score(t, s))
    c, a = np.asarray(curves), np.asarray(auc)
    return np.vstack((c[:-1], c[:-1].mean(axis=0), c[-1])), np.r_[a[:-1], a[:-1].mean(), a[-1]]


def savefig(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc(panels, labels, out):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False})
    colors = list(plt.get_cmap("tab20").colors)[:len(labels)]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), sharex=True, sharey=True)
    records = []
    for ax, (panel, data) in zip(axes.flat, panels.items()):
        require(len(data)==len(SEEDS), "Incomplete ROC panel")
        c = np.stack([r[0] for r in data])
        a = np.stack([r[1] for r in data])
        mean, sd = c.mean(axis=0), c.std(axis=0, ddof=1)
        for j, code in enumerate(labels):
            ax.plot(GRID, mean[j], color=colors[j], lw=.9, alpha=.72,
                    ls="-" if j%4<2 else "--")
        for j, ls in [(-2, "--"),(-1, "-")]:
            ax.plot(GRID, mean[j], color="black", ls=ls, lw=1.6)
            ax.fill_between(GRID, np.maximum(0,mean[j]-sd[j]), np.minimum(1,mean[j]+sd[j]),
                            color="black", alpha=.10, linewidth=0)
        ax.plot([0,1],[0,1], color=".6", ls=":", lw=.8)
        ax.set_title(panel,loc="left",fontweight="bold")
        ax.text(.98,.06, f"Macro AUC {a[:,-2].mean():.4f} ± {a[:,-2].std(ddof=1):.4f}\n"
                f"Micro AUC {a[:,-1].mean():.4f} ± {a[:,-1].std(ddof=1):.4f}",
                ha="right",va="bottom",transform=ax.transAxes,
                bbox=dict(facecolor="white",alpha=.92,edgecolor=".85",pad=3),fontsize=8)
        ax.set(xlim=(0,1),ylim=(0,1.015))
        ax.grid(alpha=.14)
        for si, seed in enumerate(SEEDS):
            for j, code in enumerate([*labels,"macro","micro"]):
                records.append(dict(panel=panel,seed=seed,label=code,auc=a[si,j]))
    handles = [Line2D([0],[0],color="black",ls="--",label="Macro-average"),
               Line2D([0],[0],color="black",label="Micro-average")]
    handles += [Line2D([0],[0],color=c,ls="-" if j%4<2 else "--",label=code)
                for j,(c,code) in enumerate(zip(colors,labels))]
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,.012))
    fig.supxlabel("False positive rate",y=.19)
    fig.supylabel("True positive rate",x=.025)
    fig.subplots_adjust(left=.085,right=.985,bottom=.25,top=.96,hspace=.23,wspace=.12)
    savefig(fig,out,"figure9_cv_roc")
    pd.DataFrame(records).to_csv(out/"figure9_auc_by_seed.csv",index=False)


def plot_deltas(deltas, out):
    wide = deltas.pivot(index="label",columns="comparator",values="delta_pp")
    wide = wide.sort_values("Baseline")
    ax = wide.plot.barh(figsize=(8,7),color=["#2878A0","#D48735"],width=.75)
    ax.axvline(0,color="black",lw=.8)
    ax.set(xlabel="STAR minus comparator (AUPRC percentage points)",ylabel="SNOMED code")
    ax.legend(title="Comparator",frameon=False)
    ax.grid(axis="x",alpha=.2)
    savefig(ax.figure,out,"per_class_ap_delta")


def main():
    q=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","labels-file","root","out"):
        q.add_argument("--"+key,type=Path,required=True)
    a=q.parse_args()
    require(not a.out.exists(),f"Output exists: {a.out}")
    df,_=load_manifest(a.manifest)
    labels=read_json(a.labels_file)
    mh=sha(a.manifest)
    require(mh==read_json(a.manifest.parent/"report.json")["manifest_sha256"],
            "Frozen manifest mismatch")
    require(len(df)==103438 and len(labels)==17 and len(set(labels))==17
            and set(df.fold)==set(range(5)) and np.isin(df[labels].to_numpy(),[0,1]).all(),
            "Unexpected legacy cohort")
    for group in ("native_signal_sha256","signal_sha256",["source","patient_id"]):
        require(not df.groupby(group).fold.nunique().gt(1).any(),f"Cross-fold group: {group}")
    folds, classes, pooled, pooled_classes, audits, configs = [],[],[],[],[],{}
    panels={f"Fold {f+1}": [] for f in range(5)} | {"Pooled OOF":[]}
    for seed in SEEDS:
        for method, name in MODELS.items():
            yy,pp=[],[]
            for fold in range(5):
                row,y,z=audit_run(a.root,name,fold,seed,mh,df,labels)
                require(name not in configs or configs[name]==row["config"],"Configuration changed across seed/fold")
                configs[name]=row["config"]
                audits.append(row)
                path=a.root/name/"cv"/f"fold_{fold}"/f"seed_{seed}"/"test_metrics.json"
                m=read_json(path)
                require(m["valid_classes"]==labels,"Missing fold class")
                base=dict(method=method,seed=seed,fold=fold)
                folds.append(base | {k:m["macro_"+k] for k in METRICS})
                for label in labels:
                    classes.append(base | {"label":label} | m["per_class"][label])
                p=sigmoid(z)
                yy.append(y);pp.append(p)
                if method=="STAR":
                    panels[f"Fold {fold+1}"].append(roc_data(y,p))
                print(f"PASS {name} seed={seed} fold={fold}",flush=True)
            y,p=np.concatenate(yy),np.concatenate(pp)
            require(len(y)==len(df),"OOF length mismatch")
            m=scores(y,p,labels)
            pooled.append(dict(method=method,seed=seed,ap=m["macro_ap"],auc=m["macro_auc"],
                               micro_ap=m["micro_ap"],micro_auc=m["micro_auc"]))
            for label in labels:
                v=m["per_class"][label]
                pooled_classes.append(dict(method=method,seed=seed,label=label,
                                           positive=v["positive"],negative=v["negative"],ap=v["ap"],auc=v["auc"]))
            if method=="STAR":
                panels["Pooled OOF"].append(roc_data(y,p))
    controls=[{k:v for k,v in c.items() if k!="augmentation"} for c in configs.values()]
    require(len(audits)==45 and all(c==controls[0] for c in controls),"Confounded or incomplete runs")
    f,c,p,pc=map(pd.DataFrame,(folds,classes,pooled,pooled_classes))
    fs,fsummary=summarize(f,["method"],METRICS)
    cs,csummary=summarize(c,["method","label"],METRICS)
    _,psummary=summarize(p,["method"],["ap","auc","micro_ap","micro_auc"])
    _,pcsummary=summarize(pc,["method","label"],["ap","auc"])
    d=contrasts(f,[])
    cd=contrasts(c,["label"])
    pdeltas=contrasts(p,[])
    pcd=contrasts(pc,["label"])
    support=df[labels].sum().rename("positive").rename_axis("label").reset_index()
    support["negative"]=len(df)-support.positive
    csummary=csummary.merge(support,on="label",validate="many_to_one")
    pcsummary=pcsummary.merge(support,on="label",validate="many_to_one")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    # A failed check must never leave a directory that looks like a completed report.
    with tempfile.TemporaryDirectory(dir=a.out.parent,prefix=".multiseed-") as tmp:
        out=Path(tmp)/"report"
        out.mkdir()
        tables={"fold_metrics":f,"seed_means":fs,"final_cv_summary":fsummary,
                "per_class_fold_metrics":c,"per_class_seed_means":cs,"per_class_summary":csummary,
                "paired_ap_deltas":d,"per_class_ap_deltas":cd,"pooled_seed_metrics":p,
                "pooled_summary":psummary,"pooled_per_class_seed":pc,"pooled_per_class_summary":pcsummary,
                "pooled_ap_deltas":pdeltas,"pooled_per_class_deltas":pcd}
        for name,table in tables.items():
            table.to_csv(out/f"{name}.csv",index=False)
        plot_roc(panels,labels,out)
        plot_deltas(cd,out)
        report=dict(manifest_sha256=mh,records=len(df),labels=labels,seeds=SEEDS,runs=audits,
                    limitations=["Fixed repeated folds, not independent samples",
                                 "Unknown identities, no near-duplicate search, retrospective closed-world labels",
                                 "Saved-artifact audit, not checkpoint replay",
                                 "ROC display grid averaged across seeds; bands are ±1 seed SD, clipped to [0,1], not CIs",
                                 "Fold mean and separate per-seed pooled rankings are different estimands"])
        (out/"provenance.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        require(not a.out.exists(),"Output appeared during analysis")
        out.rename(a.out)
    print("\n===== FINAL CV SUMMARY =====\n"+fsummary.to_string(index=False))
    print("\n===== MATCHED AP DELTAS =====\n"+d.to_string(index=False))
    print("\n===== PER-CLASS AP DELTAS =====\n"+cd.to_string(index=False))
    print("Completed:",a.out,flush=True)


if __name__=="__main__":
    main()
