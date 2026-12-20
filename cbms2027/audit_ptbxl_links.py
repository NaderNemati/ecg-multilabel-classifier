"""Verify candidate Challenge PTB-XL ↔ original PTB-XL v1.0.1 patient links.

Only records whose checksum-verified physical 12-lead waveforms agree are
marked verified. Numeric identifier correspondence alone is not evidence.
A sample audit does not authorize applying a mapping to untested records.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time
import numpy as np
import pandas as pd
from .download_cinc_https import inventory, sha, session
from .prepare_signals import challenge_read, calibrate

S3 = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.1/"


def sums(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        p = line.split(maxsplit=1)
        if len(p) != 2 or not re.fullmatch(r"[a-fA-F0-9]{64}",p[0]):
            continue
        rel = PurePosixPath(p[1].lstrip("*").removeprefix("./"))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe manifest path: {rel}")
        result[str(rel)] = p[0].lower()
    return result


def compare(x, fs, y, fs2):
    if x.shape != y.shape or fs != fs2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"verified":False,"max_abs_difference_mv":None,"rmse_mv":None}
    delta = x.astype(float)-y.astype(float)
    return {"verified":bool(np.allclose(x,y,rtol=0,atol=1e-6)),
            "max_abs_difference_mv":float(np.abs(delta).max()),
            "rmse_mv":float(np.sqrt(np.mean(delta**2)))}


def atomic_text(path, contents):
    part = path.with_name(path.name + ".tmp")
    part.write_text(contents)
    part.replace(path)


def original_get(out, rel, checksum):
    dest = out / "original" / rel
    if dest.is_file() and sha(dest) == checksum:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".tmp")
    for attempt in range(3):
        try:
            with session().get(S3 + rel, timeout=(15, 60)) as response:
                response.raise_for_status()
                content = response.content
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError("Original waveform checksum mismatch")
            part.write_bytes(content)
            part.replace(dest)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def read_previous(out, provenance, resume):
    path = out / "provenance.json"
    if path.exists():
        if not resume or json.loads(path.read_text()) != provenance:
            raise ValueError("Audit provenance differs or --resume not specified")
    else:
        if any(p.name != ".audit.lock" for p in out.iterdir()):
            raise ValueError("Cannot resume an audit without provenance; use a new directory")
        atomic_text(path, json.dumps(provenance, indent=2))
    csv = out / "links_audit.csv"
    if not csv.exists():
        return {}
    df = pd.read_csv(csv, keep_default_na=False, dtype={"record_id": str, "patient_id": str})
    if df.record_id.duplicated().any() or not df.verified.isin([True, False]).all():
        raise ValueError("Invalid audit checkpoint")
    return {row["record_id"]: row for row in df.to_dict("records")}


def checkpoint(out, rows, available, processed):
    df = pd.DataFrame(list(rows.values())).sort_values("record_id")
    verified = df.verified.astype(bool)
    atomic_text(out / "links_audit.csv", df.to_csv(index=False))
    atomic_text(out / "verified_links.csv", df.loc[verified, ["record_id", "patient_id", "strat_fold"]].to_csv(index=False))
    report = {"attempted": len(df), "verified": int(verified.sum()),
              "unverified": int((~verified).sum()),
              "available_at_start": available, "processed_this_run": processed,
              "complete_expected_cohort": len(df) == 21837 and bool(verified.all()),
              "note": "Only rows in verified_links.csv are authorized for patient-ID attachment; untested IDs remain unknown."}
    atomic_text(out / "report.json", json.dumps(report, indent=2))
    return report


def audit(cinc, metadata, out, limit=24, seed=123, workers=1, resume=False):
    cinc, metadata, out = map(lambda p: Path(p).resolve(), (cinc, metadata, out))
    if limit < 0 or not 1 <= workers <= 8:
        raise ValueError("limit must be >=0; workers must be 1..8")
    out.mkdir(parents=True, exist_ok=resume)
    with (out / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _audit(cinc, metadata, out, limit, seed, workers, resume)


def _audit(cinc, metadata, out, limit, seed, workers, resume):
    import wfdb
    original = sums(metadata / "SHA256SUMS.txt")
    if sha(metadata / "ptbxl_database.csv") != original["ptbxl_database.csv"]:
        raise ValueError("Original metadata checksum mismatch")
    meta = pd.read_csv(metadata / "ptbxl_database.csv", dtype={"patient_id": str})
    if len(meta) != 21837 or meta.patient_id.isna().any():
        raise ValueError("Invalid PTB-XL v1.0.1 metadata")
    meta = meta.set_index("ecg_id", verify_integrity=True)
    expected = inventory((cinc / "SHA256SUMS.txt").read_text().splitlines(), ["ptb-xl"])["ptb-xl"]
    candidates = [rel for rel in sorted(expected) if rel.endswith(".hea")
                  and (cinc / rel).is_file()
                  and (cinc / str(PurePosixPath(rel).with_suffix(".mat"))).is_file()]
    if not candidates:
        raise ValueError("No complete local Challenge PTB-XL pairs")
    available = len(candidates)
    provenance = {"version": 2, "cinc": str(cinc), "metadata": str(metadata),
                  "cinc_manifest_sha256": sha(cinc / "SHA256SUMS.txt"),
                  "original_manifest_sha256": sha(metadata / "SHA256SUMS.txt"),
                  "metadata_sha256": sha(metadata / "ptbxl_database.csv"),
                  "absolute_tolerance_mv": 1e-6}
    rows = read_previous(out, provenance, resume)
    by_id = {"ptb-xl:" + PurePosixPath(rel).stem: rel for rel in candidates}
    for rid, row in rows.items():
        if rid not in by_id:
            raise ValueError(f"Checkpoint recording no longer available: {rid}")
        if row["verified"]:
            ecg_id = int(rid.split(":HR")[1])
            m = meta.loc[ecg_id]
            if (row["patient_id"] != "ptb-xl:" + str(m.patient_id)
                    or int(float(row["strat_fold"])) != int(m.strat_fold)
                    or int(float(row["candidate_original_ecg_id"])) != ecg_id):
                raise ValueError(f"Checkpoint metadata mismatch: {rid}")
    candidates = [rel for rid, rel in by_id.items() if not rows.get(rid, {}).get("verified", False)]
    if limit and len(candidates) > limit:
        chosen = np.random.default_rng(seed).choice(len(candidates), size=limit, replace=False)
        candidates = [candidates[i] for i in sorted(chosen)]

    def one(rel):
        record = PurePosixPath(rel).stem
        row = {"record_id": f"ptb-xl:{record}", "candidate_original_ecg_id": None,
               "patient_id": None, "strat_fold": None, "verified": False,
               "max_abs_difference_mv": None, "rmse_mv": None, "error": ""}
        try:
            match = re.fullmatch(r"HR(\d{5})", record)
            if not match:
                raise ValueError("Unexpected Challenge identifier")
            ecg_id = int(match[1])
            row["candidate_original_ecg_id"] = ecg_id
            m = meta.loc[ecg_id]
            stem = str(m.filename_hr)
            if not re.fullmatch(r"records500/\d{5}/\d{5}_hr", stem) or not stem.endswith(f"/{ecg_id:05d}_hr"):
                raise ValueError("Original metadata file path inconsistent with ID")
            for ext in (".hea", ".mat"):
                cpath = str(PurePosixPath(rel).with_suffix(ext))
                if sha(cinc / cpath) != expected[cpath]:
                    raise ValueError("Challenge file checksum mismatch")
            for ext in (".hea", ".dat"):
                origrel = stem + ext
                original_get(out, origrel, original[origrel])
            x, fs, *_ = challenge_read(cinc / rel)
            record_wf = wfdb.rdrecord(str(out / "original" / stem), physical=False)
            y = calibrate(record_wf.d_signal.T, record_wf.sig_name, record_wf.adc_gain,
                          record_wf.baseline, record_wf.units)
            row.update(compare(x, fs, y, float(record_wf.fs)))
            if row["verified"]:
                row["patient_id"] = "ptb-xl:" + str(m.patient_id)
                row["strat_fold"] = int(m.strat_fold)
            else:
                row["error"] = "Canonical physical signals differ"
        except Exception as e:
            row.update(verified=False, patient_id=None, strat_fold=None,
                       error=f"{type(e).__name__}: {e}")
        return row

    print(f"Available pairs: {available}; pending audit: {len(candidates)}; workers: {workers}", flush=True)
    processed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(candidates), 128):
            for row in pool.map(one, candidates[start:start+128]):
                rows[row["record_id"]] = row
                processed += 1
            report = checkpoint(out, rows, available, processed)
            print(f"{processed}/{len(candidates)} audited this run; cumulative verified={report['verified']}", flush=True)
    report = checkpoint(out, rows, available, processed)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cinc",required=True)
    p.add_argument("--metadata",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--limit",type=int,default=24)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--workers", type=int, default=1, choices=range(1,9))
    p.add_argument("--resume", action="store_true")
    a=p.parse_args()
    audit(a.cinc,a.metadata,a.out,a.limit,a.seed,a.workers,a.resume)


if __name__=="__main__":
    main()
