"""Attach only waveform-verified original PTB-XL patient identities to an inventory.

Recheck release provenance, audit consistency and raw/preprocessed signal hashes.
Unverified rows stay unknown; original strat_fold is retained as metadata, not
silently adopted as the manuscript's five-fold partition.
"""
import argparse
import fcntl
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
import pandas as pd

from .audit_ptbxl_links import sums
from .download_cinc_https import inventory, sha
from .prepare_signals import challenge_read, digest


def merge_verified(frame, links):
    required = {"record_id", "dataset", "patient_id", "group_is_record"}
    if not required.issubset(frame) or frame.empty or set(frame.dataset) != {"ptb-xl"}:
        raise ValueError("Expected a nonempty PTB-XL inventory")
    if frame.record_id.duplicated().any() or links.record_id.duplicated().any():
        raise ValueError("Duplicate recording ID")
    if not frame.record_id.str.fullmatch(r"ptb-xl:HR\d{5}").all():
        raise ValueError("Invalid PTB-XL record ID")
    if not frame.group_is_record.astype(str).str.lower().isin(["true", "1"]).all():
        raise ValueError("Expected original inventory with record-proxy status")
    if frame.patient_id.notna().any() and frame.patient_id.fillna("").str.strip().ne("").any():
        raise ValueError("Expected empty original patient identifiers")
    if not links.patient_id.str.fullmatch(r"ptb-xl:\d+(?:\.0+)?").all():
        raise ValueError("Invalid verified patient identifiers")
    folds = pd.to_numeric(links.strat_fold, errors="raise")
    if not folds.isin(range(1, 11)).all():
        raise ValueError("Invalid original stratification folds")
    links = links[["record_id", "patient_id", "strat_fold"]].copy()
    links["strat_fold"] = folds.astype(int)
    if (links.groupby("patient_id").strat_fold.nunique() > 1).any():
        raise ValueError("Original patient appears in multiple original folds")
    out = frame.copy().drop(columns=["patient_id"]).merge(
        links.rename(columns={"strat_fold": "ptbxl_original_strat_fold"}),
        on="record_id", how="left", validate="one_to_one")
    out["group_is_record"] = out.patient_id.isna()
    out["patient_link_verified"] = ~out.group_is_record
    out["ptbxl_original_strat_fold"] = out.ptbxl_original_strat_fold.astype("Int64")
    return out


def attach(inventory_path, audit_dir, out_dir, require_all=True):
    inventory_path, audit_dir, out_dir = map(lambda p: Path(p).resolve(),
                                            (inventory_path, audit_dir, out_dir))
    if out_dir.exists():
        raise FileExistsError(out_dir)
    with (audit_dir / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        prov = json.loads((audit_dir / "provenance.json").read_text())
        if prov.get("version") != 2 or prov.get("absolute_tolerance_mv") != 1e-6:
            raise ValueError("Unsupported audit provenance")
        cinc, meta_root = Path(prov["cinc"]), Path(prov["metadata"])
        for path, key in [(cinc / "SHA256SUMS.txt", "cinc_manifest_sha256"),
                          (meta_root / "SHA256SUMS.txt", "original_manifest_sha256"),
                          (meta_root / "ptbxl_database.csv", "metadata_sha256")]:
            if sha(path) != prov[key]:
                raise ValueError(f"Audit provenance mismatch: {path}")
        original = sums(meta_root / "SHA256SUMS.txt")
        if prov["metadata_sha256"] != original["ptbxl_database.csv"]:
            raise ValueError("Original patient metadata checksum mismatch")
        meta = pd.read_csv(meta_root / "ptbxl_database.csv",
                           dtype={"patient_id": str}).set_index("ecg_id", verify_integrity=True)
        if len(meta) != 21837 or meta.patient_id.isna().any():
            raise ValueError("Invalid original metadata")
        audit = pd.read_csv(audit_dir / "links_audit.csv", dtype={"record_id": str, "patient_id": str})
        links = pd.read_csv(audit_dir / "verified_links.csv", dtype={"record_id": str, "patient_id": str})
        report = json.loads((audit_dir / "report.json").read_text())
        if audit.record_id.duplicated().any() or not audit.verified.isin([True, False]).all():
            raise ValueError("Invalid audit checkpoint")
        confirmed = audit.loc[audit.verified, ["record_id", "patient_id", "strat_fold"]]
        def canonical(df):
            return df.sort_values("record_id").reset_index(drop=True).astype(
                {"record_id": str, "patient_id": str, "strat_fold": int})
        if not canonical(confirmed).equals(canonical(links)):
            raise ValueError("Verified links and audit checkpoint differ")
        if report["verified"] != len(links) or report["attempted"] != len(audit):
            raise ValueError("Audit report and link table disagree")
        for r in links.itertuples(index=False):
            match = re.fullmatch(r"ptb-xl:HR(\d{5})", r.record_id)
            if not match:
                raise ValueError("Unexpected verified record ID")
            m = meta.loc[int(match[1])]
            if r.patient_id != "ptb-xl:" + str(m.patient_id) or int(r.strat_fold) != int(m.strat_fold):
                raise ValueError(f"Original metadata mismatch: {r.record_id}")
        frame = pd.read_csv(inventory_path, dtype={"patient_id": str, "record_id": str, "raw_labels": str})
        linked = merge_verified(frame, links)
        if require_all and (len(frame) != 21837 or not report["complete_expected_cohort"]
                            or linked.group_is_record.any()):
            raise ValueError("Full cohort or all verified patient links not yet available")
        expected = inventory((cinc / "SHA256SUMS.txt").read_text().splitlines(), ["ptb-xl"])["ptb-xl"]
        by_id = {"ptb-xl:" + PurePosixPath(p).stem: p for p in expected if p.endswith(".hea")}
        if len(by_id) != 21837:
            raise ValueError("Unexpected duplicate release IDs")
        selected = linked.loc[linked.patient_link_verified]
        if selected.empty:
            raise ValueError("No matching verified links in input inventory")
        for i, r in enumerate(selected.itertuples(index=False), 1):
            rel = by_id[r.record_id]
            header = cinc / rel
            mat = header.with_suffix(".mat")
            if Path(r.raw_path).resolve() != mat.resolve():
                raise ValueError(f"Raw inventory path differs: {r.record_id}")
            for p in (header, mat):
                if sha(p) != expected[str(p.relative_to(cinc))]:
                    raise ValueError(f"Raw release checksum mismatch: {p}")
            x, fs, _, _, labels, _ = challenge_read(header)
            if digest(x, fs) != r.native_signal_sha256 or str(labels) != str(r.raw_labels):
                raise ValueError(f"Native signal/diagnosis mismatch: {r.record_id}")
            y = np.load(r.path, allow_pickle=False)
            if digest(y, r.fs) != r.signal_sha256:
                raise ValueError(f"Preprocessed signal mismatch: {r.record_id}")
            if i % 500 == 0 or i == len(selected):
                print(f"{i}/{len(selected)} inventory links rechecked", flush=True)
        summary = {"records": len(linked), "linked": len(selected),
                   "unknown_patients": int(linked.group_is_record.sum()),
                   "verified_unique_patients": int(selected.patient_id.nunique()),
                   "complete_expected_cohort": len(linked) == 21837 and len(selected) == 21837,
                   "inventory_sha256": sha(inventory_path),
                   "verified_links_sha256": sha(audit_dir / "verified_links.csv"),
                   "audit_provenance": prov,
                   "label_harmonization": "NOT PERFORMED"}
        out_dir.mkdir(parents=True, exist_ok=False)
        linked.to_csv(out_dir / "inventory.csv", index=False)
        (out_dir / "report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", required=True)
    p.add_argument("--audit", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-partial", action="store_true", help="Exploratory; retain unverified rows as unknown")
    a = p.parse_args()
    attach(a.inventory, a.audit, a.out, require_all=not a.allow_partial)


if __name__ == "__main__":
    main()
