"""Exploratory SPH/PTB-XL label matrices using explicit positives and conservative normal controls."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import pandas as pd

from .audit_ptbxl_links import sums
from .manifest import load_manifest

# Challenge 2021 scoring equivalence, not proof of clinical interchangeability.
RBBB = "59118001"
CRBBB = "713427006"
SR = "426783006"


def normal_candidate(scp, codes):
    # Never infer a normal ECG merely from a sinus rhythm code.
    return (set(scp).issubset({"NORM", "SR"}) and scp.get("NORM") == 100
            and codes == {SR})


def parse_codes(raw):
    codes = {s.strip() for s in re.split("[,;]", str(raw)) if s.strip()}
    if not codes or any(not re.fullmatch(r"\d+", code) for code in codes):
        raise ValueError(f"Invalid SNOMED statement: {raw}")
    return codes


def prepare(qc, sph, labels, meta, include_rbbb_group=False):
    if set(qc.dataset) != {"sph", "ptb-xl"} or set(sph.dataset) != {"sph"}:
        raise ValueError("Expected joint QC and frozen SPH inputs")
    if qc.record_id.duplicated().any() or sph.record_id.duplicated().any():
        raise ValueError("Repeated record IDs")
    if not qc.qc_keep_primary.astype(str).str.lower().isin(["true", "1"]).all():
        raise ValueError("QC primary input required")
    if not qc.group_is_record.astype(str).str.lower().isin(["false", "0"]).all():
        raise ValueError("Verified patients required")
    if qc.patient_id.isna().any():
        raise ValueError("Missing patient IDs")
    if len(labels) != 16 or RBBB not in labels or SR in labels:
        raise ValueError("Unexpected frozen SPH classes")
    targets = list(labels) if include_rbbb_group else [c for c in labels if c != RBBB]
    # Reuse frozen SPH labels only for records surviving joint QC, and verify identity.
    current = qc.loc[qc.dataset == "sph"].set_index("record_id")
    s = sph.loc[sph.record_id.isin(current.index)].copy()
    indexed = s.set_index("record_id")
    for col in ("patient_id", "path", "signal_sha256", "native_signal_sha256"):
        if not indexed[col].astype(str).equals(current.loc[indexed.index, col].astype(str)):
            raise ValueError(f"SPH inventory changed: {col}")
    s = s.rename(columns={"fold": "sph_original_fold"})
    s = s.drop(columns=[c for c in labels if c not in targets])
    p = qc.loc[qc.dataset == "ptb-xl"].copy().reset_index(drop=True)
    if set(p.label_system) != {"SNOMED"} or not p.record_id.str.fullmatch(r"ptb-xl:HR\d{5}").all():
        raise ValueError("Unexpected PTB-XL identifiers/labels")
    if not p.patient_link_verified.astype(str).str.lower().isin(["true", "1"]).all():
        raise ValueError("PTB-XL links must be verified")
    p["ecg_id"] = p.record_id.str.extract(r"HR(\d+)")[0].astype(int)
    p = p.merge(meta[["ecg_id", "patient_id", "scp_codes", "strat_fold"]],
                on="ecg_id", how="left", validate="one_to_one", suffixes=("", "_original"))
    if p.patient_id_original.isna().any() or not (p.patient_id == "ptb-xl:" + p.patient_id_original).all():
        raise ValueError("Patient metadata mismatch")
    if not (p.ptbxl_original_strat_fold == p.strat_fold).all():
        raise ValueError("PTB-XL original folds mismatch")
    if (p.groupby("patient_id").strat_fold.nunique() != 1).any():
        raise ValueError("Patient leakage in original PTB-XL folds")
    codes = p.raw_labels.map(parse_codes)
    scp = p.scp_codes.map(ast.literal_eval)
    if not scp.map(lambda v: isinstance(v, dict)).all():
        raise ValueError("Invalid SCP metadata")
    controls = pd.Series([normal_candidate(a, b) for a,b in zip(scp,codes)], index=p.index)
    p["normal_control_candidate"] = controls
    aliases = {RBBB: {RBBB, CRBBB}} if include_rbbb_group else {}
    for c in targets:
        p[c] = -1
        p.loc[controls, c] = 0
        p.loc[codes.map(lambda v: bool(v & aliases.get(c, {c}))), c] = 1
    p["candidate_negative_policy"] = "explicit-NORM100-optional-SR-and-only-SNOMED-SR"
    p["annotation_assumed_complete"] = False
    s["study_stage"] = p["study_stage"] = "exploratory_joint"
    p = p.drop(columns=["patient_id_original", "scp_codes", "strat_fold"])
    out = pd.concat([s, p], ignore_index=True, sort=False)
    before = len(out)
    out = out.loc[out[targets].ge(0).any(axis=1)].copy()
    counts = {}
    for dataset, frame in out.groupby("dataset"):
        counts[dataset] = {"records":len(frame), "patients":int(frame.patient_id.nunique()),
                           "classes":{c: {"positive":int(frame[c].eq(1).sum()),
                                          "negative":int(frame[c].eq(0).sum()),
                                          "unknown":int(frame[c].eq(-1).sum())} for c in targets}}
        if any(not (v["positive"] and v["negative"]) for v in counts[dataset]["classes"].values()):
            raise ValueError(f"{dataset}: a selected class has no positive or negative support")
    report = {"publication_ready": False, "labels": targets, "records":len(out),
              "excluded_all_unknown_from_candidate":before-len(out), "ptbxl_normal_controls":int(controls.sum()),
              "ptbxl_RBBB_direct":int(codes.map(lambda x:RBBB in x).sum()),
              "ptbxl_CRBBB_direct":int(codes.map(lambda x:CRBBB in x).sum()),
              "rbbb_group_included":include_rbbb_group, "by_dataset":counts,
              "note":"Unknown nonreported labels remain -1; normal controls are exploratory assumptions. Exact primary labels; optional RBBB/CRBBB grouped endpoint is a separate sensitivity analysis."}
    return out, report


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--qc", required=True)
    q.add_argument("--sph", required=True)
    q.add_argument("--labels-file", required=True)
    q.add_argument("--metadata", required=True, help="PTB-XL 1.0.1 metadata directory")
    q.add_argument("--out", required=True)
    q.add_argument("--include-rbbb-group", action="store_true")
    a = q.parse_args()
    metadata = Path(a.metadata)
    m = metadata/"ptbxl_database.csv"
    if hashlib.sha256(m.read_bytes()).hexdigest() != sums(metadata/"SHA256SUMS.txt")["ptbxl_database.csv"]:
        raise ValueError("PTB-XL metadata checksum mismatch")
    qc = pd.read_csv(a.qc, dtype={"record_id":str, "patient_id":str, "raw_labels":str}, low_memory=False)
    sph, found = load_manifest(a.sph)
    labels = json.loads(Path(a.labels_file).read_text())
    if found != labels:
        raise ValueError("SPH label order mismatch")
    meta = pd.read_csv(m, dtype={"patient_id":str})
    frame, report = prepare(qc, sph, labels, meta, a.include_rbbb_group)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=False)
    for name, part in [("joint", frame), ("sph",frame.loc[frame.dataset=="sph"]),
                       ("ptbxl",frame.loc[frame.dataset=="ptb-xl"])]:
        part.to_csv(root/f"{name}_candidate.csv", index=False)
    (root/"labels.json").write_text(json.dumps(report["labels"], indent=2))
    (root/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
