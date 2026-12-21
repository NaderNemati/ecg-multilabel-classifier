"""Audit patient linkage for the classic PTB database (not PTB-XL).

The numeric suffix provides only a candidate, never a verified identity.
Verify both releases by SHA256 and compare canonical 12-lead physical signals.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time

import numpy as np
import pandas as pd

from .audit_ptbxl_links import compare, sums, atomic_text
from .download_cinc_https import inventory, session, sha
from .prepare_signals import LEADS, calibrate, challenge_read, digest

BASES = ("https://physionet-open.s3.amazonaws.com/ptbdb/1.0.0/",
         "https://physionet.org/files/ptbdb/1.0.0/")


def candidate_index(original):
    out = {}
    for rel in sorted(original):
        p = PurePosixPath(rel)
        if p.suffix != ".hea" or len(p.parts) != 2:
            continue
        if not re.fullmatch(r"patient\d{3}", p.parts[0]):
            continue
        match = re.fullmatch(r"s(\d{4})[a-z_]*", p.stem, re.I)
        if not match:
            continue
        if str(p.with_suffix(".dat")) not in original:
            raise ValueError(f"Original record missing .dat: {rel}")
        out.setdefault(match[1], []).append(rel)
    return out


def get_original(root, rel, checksum):
    path = root / rel
    if path.is_file() and sha(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        for base in BASES:
            try:
                with session().get(base + rel, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    content = response.content
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise ValueError("Original checksum mismatch")
                part = path.with_name(path.name + ".tmp")
                part.write_bytes(content)
                part.replace(path)
                return
            except Exception as e:
                last = e
        time.sleep(2**attempt)
    raise RuntimeError(f"Download failed for {rel}: {last}")


def original_waveform(root, rel, original):
    import wfdb
    path = PurePosixPath(rel)
    get_original(root, rel, original[rel])
    stem = str(root / path.with_suffix(""))
    header = wfdb.rdheader(stem)
    names = [str(n).lower().strip() for n in header.sig_name]
    if any(names.count(n) != 1 for n in LEADS):
        raise ValueError("Original header does not contain 12 unique standard leads")
    indices = [names.index(n) for n in LEADS]
    if {header.file_name[i] for i in indices} != {path.with_suffix(".dat").name}:
        raise ValueError("Standard leads do not refer to expected .dat file")
    dat = str(path.with_suffix(".dat"))
    get_original(root, dat, original[dat])
    record = wfdb.rdrecord(stem, channels=indices, physical=False)
    y = calibrate(record.d_signal.T, record.sig_name, record.adc_gain,
                  record.baseline, record.units)
    return y, float(record.fs)


def audit(cinc, metadata, out, limit=24, seed=123, workers=4):
    cinc, metadata, out = map(lambda p: Path(p).resolve(), (cinc, metadata, out))
    if limit < 0 or not 1 <= workers <= 4:
        raise ValueError("Invalid limit or workers")
    original = sums(metadata)
    candidates = candidate_index(original)
    if sum(map(len, candidates.values())) != 549:
        raise ValueError("Expected 549 original PTB header/signal pairs")
    expected = inventory((cinc / "SHA256SUMS.txt").read_text().splitlines(), ["ptb"])["ptb"]
    headers = sorted(p for p in expected if p.endswith(".hea"))
    if limit and limit < len(headers):
        chosen = np.random.default_rng(seed).choice(len(headers), limit, replace=False)
        headers = [headers[i] for i in sorted(chosen)]
    out.mkdir(parents=True, exist_ok=False)
    atomic_text(out / "provenance.json", json.dumps({
        "cinc": str(cinc), "cinc_manifest_sha256": sha(cinc / "SHA256SUMS.txt"),
        "original_manifest": str(metadata), "original_manifest_sha256": sha(metadata),
        "original_release": "ptbdb/1.0.0", "absolute_tolerance_mv": 1e-6,
        "seed": seed, "limit": limit}, indent=2))

    def one(rel):
        stem = PurePosixPath(rel).stem
        row = dict(record_id="ptb:" + stem, original_record="", patient_id="",
                   verified=False, native_signal_sha256="", max_abs_difference_mv=None,
                   rmse_mv=None, candidate_count=0, error="")
        try:
            match = re.fullmatch(r"S(\d{4})", stem)
            if not match:
                raise ValueError("Unexpected Challenge record identifier")
            for ext in (".hea", ".mat"):
                p = str(PurePosixPath(rel).with_suffix(ext))
                if sha(cinc / p) != expected[p]:
                    raise ValueError("Challenge checksum mismatch")
            x, fs, *_ = challenge_read(cinc / rel)
            possibles = candidates.get(match[1], [])
            row["candidate_count"] = len(possibles)
            matches = []
            for cand in possibles:
                y, fs2 = original_waveform(out / "original", cand, original)
                result = compare(x, fs, y, fs2)
                if result["verified"]:
                    matches.append((cand, result))
                else:
                    row.update(result)
            if len(matches) != 1:
                raise ValueError(f"Expected one waveform match; got {len(matches)}")
            cand, result = matches[0]
            row.update(result, original_record=cand, patient_id="ptb:" + PurePosixPath(cand).parts[0],
                       native_signal_sha256=digest(x, fs))
        except Exception as e:
            row.update(verified=False, patient_id="", error=f"{type(e).__name__}: {e}")
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(one, headers), 1):
            rows.append(row)
            if i % 24 == 0 or i == len(headers):
                print(f"{i}/{len(headers)}; verified={sum(r['verified'] for r in rows)}", flush=True)
                df = pd.DataFrame(rows)
                atomic_text(out / "links_audit.csv", df.to_csv(index=False))
                atomic_text(out / "verified_links.csv", df.loc[df.verified, [
                    "record_id", "patient_id", "original_record", "native_signal_sha256"]].to_csv(index=False))
    df = pd.DataFrame(rows)
    summary = {"attempted": len(df), "verified": int(df.verified.sum()),
               "unverified": int((~df.verified).sum()),
               "unique_verified_patients": int(df.loc[df.verified, "patient_id"].nunique()),
               "complete_expected_cohort": len(df) == 516 and bool(df.verified.all()),
               "note": "Unverified and untested records have no authorized patient ID."}
    atomic_text(out / "report.json", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cinc", required=True)
    p.add_argument("--original-checksums", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    audit(a.cinc, a.original_checksums, a.out, a.limit, a.seed, a.workers)


if __name__ == "__main__":
    main()
