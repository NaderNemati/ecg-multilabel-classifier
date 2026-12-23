"""Training-only calibration and audited multi-seed augmentation reporting.
No classifier result is used to choose the perturbation strengths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .augment import detect_peaks, original_star, resample
from .benchmark_augment import MODES, GRIDS, perturb, relative_l2
from .data import read_signal
from .manifest import load_manifest, split
from .audit_full_runs import audit_run, EXPERIMENTS, require, sha, read_json
from .multiseed_final import SEEDS, METRICS, roc_data, plot_roc, summarize, savefig
from .metrics import scores, sigmoid

REFERENCE = {
    "E10_physical_baseline": "No augmentation",
    "E11_physical_triangle": "Triangle (historical range)",
    "E12_physical_star": "STAR",
    "E8_physical": "STAR-PC",
}
NEW = {
    "B01_noise": ("bench_noise", "Gaussian noise"),
    "B02_scale": ("bench_scale", "Amplitude scaling"),
    "B03_shift": ("bench_shift", "Temporal shift"),
    "B04_stretch": ("bench_stretch", "Piecewise stretch"),
    "B05_sine": ("bench_sine", "Sinusoidal warp"),
    "B06_uniform": ("bench_uniform", "Uniform resampling"),
    "B07_triangle_matched": ("bench_triangle", "Triangle (calibrated)"),
}
NAMES = REFERENCE | {k:v[1] for k,v in NEW.items()}
STAR = "E12_physical_star"
BASE = "E10_physical_baseline"

def cohort(manifest, labels_file):
    df,_=load_manifest(manifest)
    labels=read_json(labels_file)
    mh=sha(manifest)
    require(mh==read_json(manifest.parent/"report.json")["manifest_sha256"],"Manifest changed")
    require(len(df)==103438 and len(labels)==17 and set(df.fold)==set(range(5))
            and set(df.units)=={"mv"} and np.isin(df[labels].to_numpy(),[0,1]).all(),"Unexpected cohort")
    for group in ("native_signal_sha256","signal_sha256",["source","patient_id"]):
        require(not df.groupby(group).fold.nunique().gt(1).any(),f"Cross-fold group: {group}")
    return df,labels,mh

def old_path(root,name,fold,seed):
    return root/name/"cv"/f"fold_{fold}"/f"seed_{seed}"

def reference_config(root,fold,mh,labels):
    m=read_json(old_path(root,STAR,fold,123)/"run.json")
    c=m["config"]
    require(m["manifest_sha256"]==mh and m["labels"]==labels and not m["smoke"]
            and m["fold"]==fold and m["seed"]==123 and m["protocol"]=="cv"
            and (c["fs"],c["samples"],c["augmentation"],c["normalization"],c["probability"])==(250,4096,"star","none",.5),
            "Wrong historical reference")
    return c

def weighted_median(values,weights):
    ix=np.argsort(values)
    x,w=np.asarray(values)[ix],np.asarray(weights)[ix]
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2)])

def calibrate_fold(df,labels,root,mh,fold,out,n_per_source=100):
    c=reference_config(root,fold,mh,labels)
    tr,va,te=split(df,labels,"cv",fold)
    sample=pd.concat([g.sample(min(n_per_source,len(g)),random_state=2027+fold)
                      for _,g in tr.groupby("source",sort=True)],ignore_index=True)
    require(not set(sample.record_id)&set(pd.concat([va,te]).record_id),"Calibration leakage")
    weights=tr.source.value_counts()/sample.source.value_counts()
    reference=[]; grid={mode:{s:[] for s in strengths} for mode,strengths in GRIDS.items()}
    for i,r in enumerate(sample.itertuples(index=False)):
        rng=np.random.default_rng(2027+fold*100000+i)
        x=resample(read_signal(r.path),r.fs,c["fs"]).astype(np.float32)
        if x.shape[1]>c["samples"]:
            start=int(rng.integers(0,x.shape[1]-c["samples"]+1))
            x=x[:,start:start+c["samples"]]
        peaks=detect_peaks(x,c["fs"])
        y,ok=original_star(x,peaks,rng)
        w=float(weights[r.source])
        reference.append(dict(record_id=r.record_id,source=r.source,weight=w,
                              accepted=bool(ok),relative_l2=relative_l2(x,y)))
        for mi,(mode,strengths) in enumerate(GRIDS.items()):
            # Same random draw across strengths for a given record/operator.
            for s in strengths:
                y=perturb(x,mode,s,np.random.default_rng(4000+fold*100000+i*10+mi))
                grid[mode][s].append(relative_l2(x,y))
    ref=pd.DataFrame(reference)
    good=ref.accepted.to_numpy()
    require(good.any(),"No accepted STAR calibration samples")
    target=weighted_median(ref.relative_l2[good],ref.weight[good])
    require(target>0,"Zero STAR target")
    candidates=[]; configs={}
    for name,(mode,description) in NEW.items():
        medians={s:weighted_median(values,ref.weight) for s,values in grid[mode].items()}
        best=min(medians,key=lambda s:abs(medians[s]-target))
        for s,m in medians.items():
            candidates.append(dict(fold=fold,method=name,strength=s,median_relative_l2=m,
                                   target=target,selected=s==best))
        key="time_strength" if MODES[mode]=="time" else "amplitude_strength"
        config=c|{"augmentation":mode,key:best}
        configs[name]=config
        (out/name).mkdir(parents=True,exist_ok=True)
        (out/name/f"fold_{fold}.yaml").write_text(yaml.safe_dump(config,sort_keys=True))
    ref.to_csv(out/f"calibration_records_fold_{fold}.csv",index=False)
    return dict(fold=fold,train_folds=sorted(map(int,tr.fold.unique())),samples=len(ref),
                star_accepted=int(good.sum()),weighted_acceptance=float(ref.weight[good].sum()/ref.weight.sum()),
                target_median_relative_l2=target,configs=configs,grid=candidates)

def prepare(a):
    df,labels,mh=cohort(a.manifest,a.labels_file)
    require(not a.out.exists(),"Calibration plan already exists")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent,prefix=".benchmark-") as tmp:
        out=Path(tmp)/"plan";out.mkdir()
        folds=[]
        for f in range(5):
            folds.append(calibrate_fold(df,labels,a.reference,mh,f,out,a.per_source))
            print("Calibrated fold",f,flush=True)
        # Keep classifier IDs stable while using fold-specific parameters.
        for f in range(5):
            for name in NEW:
                p=out/name/f"fold_{f}.yaml"
                d=out/f"fold_{f}";d.mkdir(exist_ok=True)
                p.rename(d/f"{name}.yaml")
        pd.DataFrame([r for f in folds for r in f["grid"]]).to_csv(out/"calibration_grid.csv",index=False)
        plan=dict(manifest_sha256=mh,labels=labels,records=len(df),seeds=list(SEEDS),
                  policy="Train-only source-weighted median relative L2; conditional on accepted STAR. Comparator medians use all selected records. Approximate, not timing/amplitude or clinical matching.",
                  folds=folds)
        (out/"plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False))
        out.rename(a.out)

def report(a):
    df,labels,mh=cohort(a.manifest,a.labels_file)
    plan=read_json(a.plan/"plan.json")
    require(plan["manifest_sha256"]==mh and plan["labels"]==labels and plan["seeds"]==list(SEEDS)
            and [f["fold"] for f in plan["folds"]]==list(range(5)),"Wrong calibration plan")
    EXPERIMENTS.update({k:("none",v[0]) for k,v in NEW.items()})
    rows=[]; classes=[]; pooled=[]; audit=[]; srcrows=[]
    panels={m:{f"Fold {f+1}":[] for f in range(5)}|{"Pooled OOF":[]} for m in NAMES}
    for seed in SEEDS:
        for name in NAMES:
            yy=[];pp=[];ss=[]
            for f in range(5):
                root=a.reference if name in REFERENCE and (name!="E8_physical" or seed==123) else a.root
                r,y,z=audit_run(root,name,f,seed,mh,df,labels)
                c=reference_config(a.reference,f,mh,labels)
                expected=(plan["folds"][f]["configs"][name] if name in NEW else
                          c|{"augmentation":EXPERIMENTS[name][1]})
                # Existing STAR-PC configuration uses the historical default time/amplitude.
                require(r["config"]==expected,f"Confounded settings: {name}, {f}, {seed}")
                p=sigmoid(z);yy.append(y);pp.append(p)
                ss.extend(df.loc[df.fold==f,"source"].tolist())
                m=read_json(old_path(root,name,f,seed)/"test_metrics.json")
                require(m["valid_classes"]==labels,"Unexpected class support")
                base=dict(method=name,seed=seed,fold=f)
                rows.append(base|{k:m["macro_"+k] for k in METRICS})
                for l in labels:
                    classes.append(base|{"label":l}|{k:m["per_class"][l][k] for k in METRICS})
                panels[name][f"Fold {f+1}"].append(roc_data(y,p))
                audit.append(r)
                print("PASS",name,seed,f,flush=True)
            y,p,s=np.concatenate(yy),np.concatenate(pp),np.asarray(ss)
            require(len(y)==len(df),"OOF length mismatch")
            m=scores(y,p,labels)
            pooled.append(dict(method=name,seed=seed,ap=m["macro_ap"],auc=m["macro_auc"],
                               micro_ap=m["micro_ap"],micro_auc=m["micro_auc"]))
            for source in sorted(set(s)):
                m=scores(y[s==source],p[s==source],labels)
                srcrows.append(dict(method=name,seed=seed,source=source,ap=m["macro_ap"],auc=m["macro_auc"]))
            panels[name]["Pooled OOF"].append(roc_data(y,p))
    f,cl,po,src=map(pd.DataFrame,(rows,classes,pooled,srcrows))
    _,summary=summarize(f,["method"],METRICS)
    _,class_summary=summarize(cl,["method","label"],METRICS)
    _,pooled_summary=summarize(po,["method"],["ap","auc","micro_ap","micro_auc"])
    _,source_summary=summarize(src,["method","source"],["ap","auc"])
    wide=f.pivot(index=["seed","fold"],columns="method",values="ap")
    delta=[]
    for name in NAMES:
        if name==STAR: continue
        d=wide[STAR]-wide[name]
        by_seed=d.groupby("seed").mean()
        delta.append(dict(comparator=name,delta_pp=100*by_seed.mean(),
                          seed_sd_pp=100*by_seed.std(ddof=1),wins=int((d>0).sum()),pairs=len(d)))
    require(not a.out.exists(),"Report exists")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent,prefix=".benchmark-report-") as tmp:
        out=Path(tmp)/"report";out.mkdir()
        for name,t in {"fold_metrics":f,"summary":summary,"class_summary":class_summary,
                       "pooled_summary":pooled_summary,"source_summary":source_summary,
                       "paired_ap_deltas":pd.DataFrame(delta)}.items():
            t.to_csv(out/f"{name}.csv",index=False)
        for name in NAMES:
            plot_roc(panels[name],labels,out,"roc_"+name)
        order=summary.sort_values("ap_mean")
        fig,ax=plt.subplots(figsize=(8,5.5))
        ax.barh([NAMES[x] for x in order.method],100*order.ap_mean,
                xerr=100*order.ap_std,color=["#237a68" if x==STAR else "#718ca4" for x in order.method],
                capsize=3)
        ax.set(xlabel="Macro AUPRC (%)",xlim=(0,100))
        ax.grid(axis="x",alpha=.2);fig.tight_layout()
        savefig(fig,out,"augmentation_benchmark")
        # A standalone LaTeX table for the revised manuscript, generated only after all checks.
        lines=[r"\begin{table*}[htbp]",r"\centering\small",
               r"\caption{Full-cohort augmentation benchmark: mean (SD) across three training seeds of five-fold means. Calibrated methods use training-only median relative $L_2$ matching. SD is descriptive.}",
               r"\label{tab:expanded-augmentation}",r"\begin{tabular}{lrrr}\toprule",
               r"Augmentation & Macro AP (SD) & Macro AUROC (SD) & Macro F1 (SD)\\\midrule"]
        for r in summary.sort_values("ap_mean",ascending=False).itertuples():
            lines.append(NAMES[r.method]+" & "+" & ".join(f"{getattr(r,k+'_mean'):.5f} ({getattr(r,k+'_std'):.5f})" for k in ("ap","auc","f1"))+r"\\")
        lines.extend([r"\bottomrule\end{tabular}",r"\end{table*}"])
        (out/"augmentation_benchmark_table.tex").write_text("\n".join(lines)+"\n")
        grid=pd.DataFrame([r for f in plan["folds"] for r in f["grid"]])
        grid.to_csv(out/"calibration_grid.csv",index=False)
        selected=grid.loc[grid.selected].copy()
        selected["relative_gap"]=(selected.median_relative_l2-selected.target)/selected.target
        selected.to_csv(out/"calibration_selected.csv",index=False)
        wide=class_summary.pivot(index="label",columns="method",values="ap_mean")
        improvement=100*(wide[STAR].to_numpy()[:,None]-wide.drop(columns=STAR).to_numpy())
        fig,ax=plt.subplots(figsize=(11,7))
        bound=max(.1,float(np.abs(improvement).max()))
        im=ax.imshow(improvement,aspect="auto",cmap="RdBu",vmin=-bound,vmax=bound)
        ax.set_xticks(range(len(wide.columns)-1),[NAMES[v] for v in wide.columns if v!=STAR],rotation=45,ha="right")
        ax.set_yticks(range(len(wide)),wide.index)
        ax.set_ylabel("SNOMED code")
        fig.colorbar(im,ax=ax,label="STAR minus comparator (AUPRC percentage points)")
        fig.tight_layout();savefig(fig,out,"augmentation_class_deltas")
        best=summary.sort_values("ap_mean",ascending=False).iloc[0]
        star=summary.set_index("method").loc[STAR]
        matched=int((selected.relative_gap.abs()<=.10).sum())
        prose=(
            f"The expanded benchmark contains {len(audit)} audited runs across {len(NAMES)} methods, five folds and three seeds. "
            f"The highest observed fold-mean macro AP was {best.ap_mean:.5f} ({NAMES[best.method]}), compared with {star.ap_mean:.5f} for STAR. "
            f"The selected training-sample median relative distance was within 10 percent of the STAR target in {matched} of {len(selected)} calibrated method--fold pairs. "
            "This is a numerical diagnostic, not clinical or exact perturbation equivalence. "
            "The comparisons remain exploratory; fold and seed repeats share observations.\n")
        (out/"augmentation_benchmark_results.tex").write_text(
            prose+r"\input{benchmark/augmentation_benchmark_table.tex}"+"\n"+
            r"\begin{figure*}[htbp]\centering"+
            r"\includegraphics[width=.85\textwidth]{benchmark/augmentation_benchmark.pdf}"+
            r"\caption{Full-cohort augmentation comparison. Bars are three-seed means of fold macro AP; error bars are seed SD.}"+
            r"\label{fig:expanded-augmentation}\end{figure*}"+"\n")
        (out/"report.json").write_text(json.dumps(dict(records=len(df),manifest_sha256=mh,
            labels=labels,seeds=list(SEEDS),runs=audit,calibration_policy=plan["policy"],
            contrasts=delta,limitations=["Retrospective labels and unknown identities",
            "Single scalar distance calibration; biological severity and time/amplitude perturbations not equalized",
            "Shared folds; paired wins are descriptive, not independent trials",
            "New methods are explicit implementations, not exact historical or published reimplementations"]),indent=2,allow_nan=False))
        out.rename(a.out)

def main():
    q=argparse.ArgumentParser(description=__doc__)
    sp=q.add_subparsers(dest="cmd",required=True)
    for cmd in ("prepare","report"):
        p=sp.add_parser(cmd)
        for k in ("manifest","labels-file","reference","out"):
            p.add_argument("--"+k,type=Path,required=True)
        if cmd=="prepare": p.add_argument("--per-source",type=int,default=100)
        else:
            p.add_argument("--plan",type=Path,required=True)
            p.add_argument("--root",type=Path,required=True)
    a=q.parse_args()
    (prepare if a.cmd=="prepare" else report)(a)
if __name__=="__main__":main()
