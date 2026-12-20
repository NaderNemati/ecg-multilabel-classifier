"""Audit SPH AHA-to-SNOMED harmonization without inventing rhythm labels.

Uses the historical crosswalk as provenance, with one explicit semantic correction:
AHA 82 is prolonged PR interval, not necessarily first-degree AV block.
Candidate labels are 1=explicit mapped positive, -1=unknown, optionally 0 for
supported abnormalities in explicitly normal-only ECGs. This is an audit matrix,
not a publication-ready training manifest or validation of annotation completeness.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import pandas as pd

LEGACY = ("426783006","426177001","164934002","427393009","713426002",
          "427084000","59118001","164889003","59931005","47665007",
          "445118002","39732003","164890007","164909002","270492004",
          "251146004","284470004")
TARGETS = LEGACY + ("164947007",)
SINUS = "426783006"
NORMAL_AHA = "1"
PR_AHA = "82"
PR_SNOMED = "164947007"

def codes(value):
    return {p.strip() for p in str(value).split(";") if p.strip()}

def valid_aha(code, dictionary):
    return all(x in dictionary for x in code.split("+"))

def construct_map(crosswalk, aha_dictionary, snomed_dictionary):
    if not {"AHA_Code","SNOMEDCTCode"}.issubset(crosswalk.columns):
        raise ValueError("Missing historical mapping columns")
    aha = set(aha_dictionary.Code.astype(str).str.strip())
    snomed = set(snomed_dictionary.SNOMEDCTCode.astype(str).str.strip())
    if not set(TARGETS).issubset(snomed):
        raise ValueError(f"Selected SNOMED targets absent from official dictionaries: {set(TARGETS)-snomed}")
    mapping = {}
    for r in crosswalk.itertuples(index=False):
        a,b = str(r.AHA_Code).strip(),str(r.SNOMEDCTCode).strip()
        if not valid_aha(a,aha) or b not in snomed:
            raise ValueError(f"Unrecognized historical code pair {a} -> {b}")
        if a in mapping and mapping[a] != b:
            raise ValueError(f"Ambiguous crosswalk: {a}")
        mapping[a] = b
    if mapping.get(PR_AHA) != "270492004":
        raise ValueError("Unexpected historical AHA 82 mapping; review before applying correction")
    desc = aha_dictionary.loc[aha_dictionary.Code.astype(str).str.strip()==PR_AHA,"Description"]
    if len(desc)!=1 or "prolonged pr" not in desc.iloc[0].lower():
        raise ValueError("AHA dictionary does not explicitly identify prolonged PR")
    mapping[PR_AHA] = PR_SNOMED
    # Never infer sinus rhythm from normal; no unsupported SR mapping.
    if NORMAL_AHA in mapping or SINUS in mapping.values():
        raise ValueError("Unexpected normal/rhythm crosswalk; review explicitly")
    return mapping, aha

def harmonize(df, mapping, aha, negative_policy):
    if negative_policy not in {"positive-only","normal-only"}:
        raise ValueError("Invalid negative policy")
    if set(df.dataset)!={"sph"} or set(df.label_system)!={"AHA"}:
        raise ValueError("Use only SPH AHA inventories")
    if df.record_id.duplicated().any() or df.raw_labels.isna().any():
        raise ValueError("Missing or repeated records/labels")
    out = df.copy().reset_index(drop=True)
    observed = set(mapping.values()) & set(TARGETS)
    unmapped = Counter()
    unmapped_only = 0
    normals = 0
    mixed_normal = 0
    for target in TARGETS:
        out[target] = -1
    for i, raw in enumerate(out.raw_labels):
        labels = codes(raw)
        if not labels or any(not valid_aha(a,aha) for a in labels):
            raise ValueError(f"Invalid AHA label set on row {i}")
        missing = labels - set(mapping) - {NORMAL_AHA}
        unmapped.update(missing)
        positive = {mapping[a] for a in labels if a in mapping} & set(TARGETS)
        if labels == {NORMAL_AHA}:
            normals += 1
            if negative_policy == "normal-only":
                out.loc[i, list(observed)] = 0
        elif NORMAL_AHA in labels:
            mixed_normal += 1
        if positive:
            out.loc[i, list(positive)] = 1
        elif labels != {NORMAL_AHA}:
            unmapped_only += 1
    # 0 values are a limited candidate assumption based on explicitly normal ECGs;
    # absence of an abnormal code on other records remains unknown.
    report = {
        "records":len(out), "negative_policy":negative_policy,
        "normal_only_ecgs":normals, "mixed_normal_codes":mixed_normal,
        "abnormal_rows_without_selected_positive":unmapped_only,
        "targets":list(TARGETS), "historical_targets":list(LEGACY),
        "explicit_mapped_targets":sorted(observed),
        "unmapped_aha_code_counts":dict(unmapped.most_common()),
        "label_counts":{t:{"positive":int((out[t]==1).sum()),
                            "negative":int((out[t]==0).sum()),
                            "unknown":int((out[t]==-1).sum())} for t in TARGETS},
        "correction":{"AHA":"82","historical":"270492004","revised":"164947007"},
        "normal_is_not_sinus_rhythm":True,
        "publication_ready":False
    }
    out["annotation_assumed_complete"] = False
    out["candidate_negative_policy"] = negative_policy
    return out,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory",required=True)
    p.add_argument("--crosswalk",required=True)
    p.add_argument("--aha-dictionary",required=True)
    p.add_argument("--snomed-dictionaries",required=True,nargs="+")
    p.add_argument("--negative-policy",choices=["positive-only","normal-only"],default="positive-only")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    df=pd.read_csv(a.inventory,dtype={"patient_id":str,"record_id":str,"raw_labels":str})
    cross=pd.read_csv(a.crosswalk,dtype=str,encoding="utf-8-sig")
    aha=pd.read_csv(a.aha_dictionary,dtype=str,encoding="utf-8-sig")
    snomed=pd.concat([pd.read_csv(x,dtype=str,encoding="utf-8-sig") for x in a.snomed_dictionaries])
    mapping,known=construct_map(cross,aha,snomed)
    candidate,report=harmonize(df,mapping,known,a.negative_policy)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    candidate.to_csv(out/"candidate_label_matrix.csv",index=False)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"crosswalk_used.json").write_text(json.dumps(mapping,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
