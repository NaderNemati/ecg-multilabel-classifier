"""Freeze a non-publication SPH-only patient-disjoint engineering pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from .manifest import load_manifest, assign_folds, split

def prepare(candidate):
    df, labels = load_manifest(candidate)
    if set(df.source) != {"sph"} or "dataset" not in df or set(df.dataset) != {"sph"}:
        raise ValueError("This runner is only for the SPH engineering pilot")
    if "candidate_negative_policy" not in df or set(df.candidate_negative_policy) != {"normal-only"}:
        raise ValueError("Expected the explicit SPH normal-only candidate matrix")
    if "qc_keep_primary" not in df or not df.qc_keep_primary.astype(str).str.lower().isin(["true","1"]).all():
        raise ValueError("Expected the primary QC-selected cohort")
    if "group_is_record" not in df or not df.group_is_record.astype(str).str.lower().isin(["false","0"]).all():
        raise ValueError("Require known patient IDs")
    selected = [k for k in labels if (df[k]==1).any() and (df[k]==0).any()]
    if not selected:
        raise ValueError("No class with known positive and negative")
    keep = df[selected].ge(0).any(axis=1)
    out = df.loc[keep].copy().reset_index(drop=True)
    out = out.drop(columns=[k for k in labels if k not in selected])
    out["study_stage"] = "engineering_pilot"
    out["fold"] = assign_folds(out, selected)
    if (out.groupby("patient_id").fold.nunique() != 1).any():
        raise ValueError("Patient leakage")
    for fold in range(5):
        split(out,selected,"cv",fold)
    report = {
        "input_records":len(df), "retained_records":len(out),
        "excluded_all_unknown":int((~keep).sum()), "unique_patients":int(out.patient_id.nunique()),
        "labels":selected, "folds":{str(k):int(v) for k,v in out.fold.value_counts().sort_index().items()},
        "support_by_fold":{str(i):{k:{"positive":int((g[k]==1).sum()),"negative":int((g[k]==0).sum())} for k in selected}
                           for i,g in out.groupby("fold")},
        "patient_disjoint":True, "publication_ready":False,
        "negative_policy":"normal-only", "purpose":"GPU engineering tests, not scientific performance"
    }
    return out,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    df,report=prepare(a.candidate)
    root=Path(a.out)
    root.mkdir(parents=True,exist_ok=False)
    manifest=root/"manifest.csv"
    df.to_csv(manifest,index=False)
    report["manifest_sha256"]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    (root/"report.json").write_text(json.dumps(report,indent=2))
    (root/"labels.json").write_text(json.dumps(report["labels"],indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="support_by_fold"},indent=2))

if __name__=="__main__":
    main()
