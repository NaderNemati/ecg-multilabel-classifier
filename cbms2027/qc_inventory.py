"""Non-destructive record-level ECG QC before label harmonization.

Exact native/resampled duplicates form connected components. Keep one stable
representative only for same-dataset, known same-patient, identical raw labels.
Quarantine all members of conflicting/uncertain components. Amplitude thresholds
are research QC criteria, not clinical cutoffs; preserve every original signal.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

REQUIRED = {"record_id", "path", "dataset", "source", "patient_id", "raw_labels",
            "label_system", "units", "native_signal_sha256", "signal_sha256",
            "max_abs_mv", "flat_leads", "group_is_record"}

def canonical_labels(value):
    return tuple(sorted({p.strip() for p in re.split(r"[,;]", str(value)) if p.strip()}))

def audit(df, primary=20.0, sensitivity=(50.0, 100.0)):
    if not REQUIRED.issubset(df.columns):
        raise ValueError(f"Missing inventory columns: {REQUIRED - set(df.columns)}")
    df = df.copy().sort_values("record_id", kind="stable").reset_index(drop=True)
    if df.record_id.duplicated().any() or df.path.duplicated().any():
        raise ValueError("Repeated inventory record ID or path")
    if set(df.units) != {"mv"}:
        raise ValueError("QC requires calibrated millivolts")
    if not np.isfinite(primary) or primary <= 0 or any(not np.isfinite(t) or t <= 0 for t in sensitivity):
        raise ValueError("Amplitude limits must be positive finite values")
    amps = pd.to_numeric(df.max_abs_mv, errors="raise")
    if not np.isfinite(amps).all() or (amps < 0).any():
        raise ValueError("Invalid amplitude inventory")
    for col in ("native_signal_sha256", "signal_sha256"):
        if not df[col].astype(str).str.fullmatch(r"[a-fA-F0-9]{64}").all():
            raise ValueError(f"Invalid/missing hashes in {col}")
    df["max_abs_mv"] = amps
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a,b)] = min(a,b)

    for col in ("native_signal_sha256", "signal_sha256"):
        first = {}
        for i, value in enumerate(df[col].str.lower()):
            if value in first:
                union(i, first[value])
            else:
                first[value] = i
    components = defaultdict(list)
    for i in range(len(df)):
        components[find(i)].append(i)
    df["duplicate_group"] = ""
    df["duplicate_status"] = "unique"
    for ids in components.values():
        if len(ids) == 1:
            continue
        rows = df.iloc[ids]
        # Dataset-scoped identity, never equate a bare ID across datasets.
        identity_known = (rows.patient_id.notna().all()
                          and rows.patient_id.astype(str).str.strip().ne("").all()
                          and rows.group_is_record.astype(str).str.lower().isin(["false", "0"]).all())
        known_same_patient = identity_known and rows.dataset.nunique() == 1 and rows.patient_id.nunique() == 1
        raw_present = rows.raw_labels.notna().all() and rows.raw_labels.astype(str).str.strip().ne("").all()
        same_labels = (raw_present and rows.label_system.nunique() == 1
                       and rows.raw_labels.map(canonical_labels).nunique() == 1)
        group_id = hashlib.sha256("\n".join(rows.record_id).encode()).hexdigest()[:20]
        df.loc[ids, "duplicate_group"] = group_id
        if not known_same_patient:
            df.loc[ids, "duplicate_status"] = "quarantine_identity"
        elif not same_labels:
            df.loc[ids, "duplicate_status"] = "quarantine_labels"
        else:
            df.loc[ids, "duplicate_status"] = "redundant"
            # Prefer the lower-amplitude copy, then stable ID (usually identical).
            keep = rows.sort_values(["max_abs_mv", "record_id"], kind="stable").index[0]
            df.loc[keep, "duplicate_status"] = "representative"
    dedup = df.duplicate_status.isin(["unique","representative"])
    df["qc_keep_dedup_only"] = dedup
    df["qc_amplitude_excluded"] = amps > primary
    df["qc_keep_primary"] = dedup & ~df.qc_amplitude_excluded
    df["qc_flat_lead_flag"] = pd.to_numeric(df.flat_leads, errors="raise") > 0
    limits = sorted(set([primary, *sensitivity]))
    for t in limits:
        df[f"qc_keep_le_{t:g}mv"] = dedup & (amps <= t)
    summary = {
        "input_records": len(df),
        "duplicate_groups": int(df.loc[df.duplicate_group.ne(""), "duplicate_group"].nunique()),
        "duplicate_status_counts": {str(k): int(v) for k,v in df.duplicate_status.value_counts().items()},
        "deduplicated_records": int(dedup.sum()),
        "primary_max_abs_mv": primary,
        "amplitude_flagged_all": int(df.qc_amplitude_excluded.sum()),
        "amplitude_exclusions_after_dedup": int((dedup & df.qc_amplitude_excluded).sum()),
        "primary_retained": int(df.qc_keep_primary.sum()),
        "flat_lead_flagged": int(df.qc_flat_lead_flag.sum()),
        "retained_by_threshold": {f"{t:g}mv": int((dedup & (amps <= t)).sum()) for t in limits},
        "retained_by_dataset": {str(k): int(v) for k,v in df.loc[df.qc_keep_primary].dataset.value_counts().items()},
        "clinical_cutoff_validated": False,
        "label_harmonization": "NOT PERFORMED",
        "near_duplicate_detection": "NOT PERFORMED"
    }
    return df, summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", nargs="+", required=True)
    p.add_argument("--out", required=True, help="New directory for audit and QC-selected inventories")
    p.add_argument("--max-mv", type=float, required=True, help="Predeclared primary record-level threshold")
    p.add_argument("--sensitivity-mv", type=float, nargs="+", default=[50,100])
    a = p.parse_args()
    frames = [pd.read_csv(x, dtype={"patient_id": str, "record_id": str, "raw_labels": str}) for x in a.inventory]
    df, summary = audit(pd.concat(frames, ignore_index=True), a.max_mv, tuple(a.sensitivity_mv))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    df.to_csv(out / "qc_audit.csv", index=False)
    df.loc[df.qc_keep_primary].to_csv(out / "inventory_primary.csv", index=False)
    df.loc[df.qc_keep_dedup_only].to_csv(out / "inventory_dedup_only.csv", index=False)
    for t in sorted(set(a.sensitivity_mv)):
        df.loc[df[f"qc_keep_le_{t:g}mv"]].to_csv(out / f"inventory_le_{t:g}mv.csv", index=False)
    (out / "report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
