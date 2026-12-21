"""Reconstruct legacy STAR labels across all eight releases, not a byte-identical reproduction.

Requires explicit 14-class selection or opt-in to repository's 17-class schema.
Historical closed-world labels and SPH rhythm imputation are reproduced for
comparison only, not validated clinical labels. Preserves verified patient
groups and marks records with unknown patient identity as record proxies.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .original_cohort_status import EXPECTED, PUBLISHED_FILTERED
from .manifest import assign_folds, split
from .harmonize_sph import LEGACY

SR = "426783006"
PR = "164947007"
AVB = "270492004"
PUBLISHED_BY_SOURCE = {"chapman_ningbo": 43814, "cpsc": 6110, "g12ec": 8892, "ptb": 21348, "sph": 23274}

def parse(value, sep=r"[,;]"):
    return {s.strip() for s in re.split(sep, str(value)) if s.strip()}

def historical_codes(value):
    labels = parse(value)
    if PR in labels:
        labels.add(AVB)
    return labels

def sph_codes(value, mapping):
    labels = parse(value, ";")
    mapped = {mapping[c] for c in labels if c in mapping} & set(LEGACY + (PR,))
    if PR in mapped:
        mapped.add(AVB)
    return mapped, labels == {"1"}

def encode(sets, labels):
    return np.array([[int(c in s) for c in labels] for s in sets], dtype=np.int8)

def load_all(root):
    frames = []
    for dataset, expected in EXPECTED.items():
        name = "full_ptbxl" if dataset=="ptb-xl" else "full_"+dataset
        path = root/"preprocessed"/name
        r = json.loads((path/"report.json").read_text())
        if not (r.get("complete") is True and r.get("pilot") is False
                and r.get("written")==expected and r.get("dataset")==dataset):
            raise ValueError(f"Incomplete release: {dataset}")
        inv = path/"inventory.csv"
        if dataset == "ptb-xl":
            linked = root/"preprocessed/linked_ptbxl_v1"
            link_report = json.loads((linked/"report.json").read_text())
            if not link_report.get("complete_expected_cohort"):
                raise ValueError("PTB-XL links incomplete")
            inv = linked/"inventory.csv"
        d = pd.read_csv(inv,dtype={"record_id":str,"patient_id":str,"raw_labels":str},low_memory=False)
        if len(d)!=expected or set(d.dataset)!={dataset} or d.raw_labels.isna().any():
            raise ValueError(f"Inventory mismatch: {dataset}")
        frames.append(d)
    d = pd.concat(frames,ignore_index=True)
    if d.record_id.duplicated().any() or d.path.duplicated().any():
        raise ValueError("Repeated record ID or path")
    return d

def reconstruct(d, mapping, targets, seed):
    if len(targets) not in {14,17} or len(set(targets))!=len(targets) or not set(targets)<=set(LEGACY):
        raise ValueError("Must provide 14 historical SNOMED classes or the explicit 17-class repository fallback")
    features = [c for c in LEGACY if c!=SR]
    cinc = d.loc[d.dataset!="sph"].copy()
    sph = d.loc[d.dataset=="sph"].copy()
    csets = [historical_codes(v) for v in cinc.raw_labels]
    pairs = [sph_codes(v,mapping) for v in sph.raw_labels]
    ssets = [v for v,_ in pairs]
    normal = np.array([v for _,v in pairs])
    # Original repository fits C=.01 logistic model to all CinC annotation vectors.
    # This is retrospective label construction, not a fold-isolated diagnostic test.
    logreg=LogisticRegression(C=.01,max_iter=1000).fit(
        encode(csets,features),np.array([SR in v for v in csets],dtype=int))
    predicted=logreg.predict(encode(ssets,features))
    for j,s in enumerate(ssets):
        # Unmapped abnormal ECGs were excluded by the historical mapping.
        if normal[j] or (s and predicted[j]):
            s.add(SR)
    combined=pd.concat([cinc,sph],ignore_index=True)
    y=encode(csets+ssets,targets)
    for i,c in enumerate(targets):
        combined[c]=y[:,i]
    combined["historical_label_policy"]="closed-world; global diagnostic-label SR imputation"
    combined["annotation_assumed_complete"]=True
    combined["candidate_negative_policy"]="historical-reproduction-only"
    keep=y.any(axis=1)
    out=combined.loc[keep].copy().reset_index(drop=True)
    unknown=out.patient_id.isna()|out.patient_id.astype(str).str.strip().eq("")
    out.loc[unknown,"patient_id"]=out.loc[unknown,"record_id"]
    out["group_is_record"]=unknown | out.group_is_record.astype(str).str.lower().isin(["true","1"])
    # Keep known patient groups while assigning unknown patients record proxies.
    # Approximate source-stratified grouped five-fold reconstruction, not archived splits.
    out["fold"]=-1
    for source,g in out.groupby("source",sort=True):
        out.loc[g.index,"fold"]=assign_folds(g,targets,seed)
    for f in range(5):
        split(out,targets,"cv",f)
    report={"raw_records":len(d),"retained":len(out),"published_filtered_reference":PUBLISHED_FILTERED,
            "difference_from_published":len(out)-PUBLISHED_FILTERED,"labels":targets,
            "unknown_identity_record_proxies":int(out.group_is_record.sum()),"publication_ready":False,
            "historical_label_policy":"closed-world, prolonged PR mapped to 1AVB, SR inferred on SPH using historical logistic procedure; normal-only SR default per manuscript",
            "fold_policy":"new source-stratified group-aware split where identity exists, otherwise recording proxies; not original archived partitions",
            "exact_duplicate_groups_across_folds":{c:int((out.groupby(c).fold.nunique()>1).sum()) for c in ("native_signal_sha256","signal_sha256")},
            "source_counts":out.source.value_counts().to_dict(),
            "published_source_counts":PUBLISHED_BY_SOURCE,
            "source_count_deltas":{s:int(out.source.eq(s).sum())-n for s,n in PUBLISHED_BY_SOURCE.items()},
            "class_support_by_fold":{str(f):{c:int(g[c].sum()) for c in targets} for f,g in out.groupby("fold")},
            "fold_counts":out.groupby(["source","fold"]).size().unstack().to_dict(),
            "note":"Do not describe this as an exact reproduction or patient-disjoint across unknown identities. Global historical label imputation is retrospective and unsuitable for confirmatory clinical claims."}
    return out,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True)
    p.add_argument("--crosswalk",required=True)
    p.add_argument("--out",required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--labels-file")
    g.add_argument("--legacy17",action="store_true")
    p.add_argument("--seed",type=int,default=123)
    a=p.parse_args()
    targets=list(LEGACY) if a.legacy17 else json.loads(Path(a.labels_file).read_text())
    cross=pd.read_csv(a.crosswalk,dtype=str,encoding="utf-8-sig")
    mapping={}
    for a_code,s_code in zip(cross.AHA_Code.str.strip(),cross.SNOMEDCTCode.str.strip()):
        if a_code in mapping and mapping[a_code]!=s_code:
            raise ValueError("Ambiguous historical mapping; inspect crosswalk")
        mapping[a_code]=s_code
    d,r=reconstruct(load_all(Path(a.root)),mapping,targets,a.seed)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    path=out/"manifest.csv"
    d.to_csv(path,index=False)
    r["manifest_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/"labels.json").write_text(json.dumps(targets,indent=2))
    (out/"report.json").write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))

if __name__=="__main__":
    main()
