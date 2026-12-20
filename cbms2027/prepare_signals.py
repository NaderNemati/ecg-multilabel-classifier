"""Prepare native PhysioNet/CinC 2021 and SPH signals; do not harmonize labels.

Outputs full-length calibrated 250 Hz arrays and a provenance inventory, NOT a
training manifest. Unknown patient IDs and original diagnosis codes are retained.
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from .augment import resample

LEADS = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")
SOURCES = {"cpsc_2018": "cpsc", "cpsc_2018_extra": "cpsc",
           "chapman_shaoxing": "chapman_ningbo", "ningbo": "chapman_ningbo",
           "georgia": "g12ec", "ptb": "ptb", "ptb-xl": "ptb", "sph": "sph"}
COUNTS = dict(zip(SOURCES, [6877, 3453, 10247, 34905, 10344, 516, 21837, 25770]))
FIELDS = ["path", "source", "dataset", "record_id", "patient_id", "group_is_record",
          "fs", "original_fs", "age", "gender", "units", "raw_labels", "label_system",
          "raw_path", "n_samples", "original_samples", "native_signal_sha256",
          "signal_sha256", "max_abs_mv", "flat_leads"]

def calibrate(digital, names, gains, baselines, units):
    x = np.asarray(digital, dtype=np.float64)
    names = [str(n).lower().strip() for n in names]
    if x.ndim != 2 or x.shape[0] != 12 or len(names) != 12 or set(names) != set(LEADS):
        raise ValueError(f"Unexpected leads/shape {names} {x.shape}")
    gain = np.asarray(gains, dtype=float)
    baseline = np.asarray(baselines, dtype=float)
    if gain.shape != (12,) or baseline.shape != (12,) or not np.isfinite(gain).all() or not np.isfinite(baseline).all() or (gain <= 0).any():
        raise ValueError("Invalid ADC gains/baselines")
    factors = {"mv": 1., "uv": .001, "v": 1000.}
    scales = [factors[str(u).lower().replace("μ", "u").replace("µ", "u")] for u in units]
    if len(scales) != 12:
        raise ValueError("Missing units")
    x = (x - baseline[:, None]) / gain[:, None] * np.asarray(scales)[:, None]
    return x[[names.index(n) for n in LEADS]].astype(np.float32)

def digest(x, fs):
    h = hashlib.sha256()
    h.update(f"{float(fs):.12g}:{x.shape}".encode())
    h.update(np.asarray(x, dtype="<f4", order="C").tobytes())
    return h.hexdigest()

def validate(x):
    if x.ndim != 2 or x.shape[0] != 12 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError(f"Invalid signal: {x.shape}")
    if not np.any(np.ptp(x, axis=1) > 0):
        raise ValueError("All leads constant")

def save_record(out, dataset, record, x, fs, age, gender, labels, system, raw_path, patient=None):
    if not record or record in {".", ".."} or Path(record).name != record:
        raise ValueError("Invalid record ID")
    validate(x)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid source sampling rate")
    y = np.asarray(resample(x, fs, 250), dtype=np.float32)
    validate(y)
    p = out / "signals" / record[:2] / (record + ".npy")
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise ValueError(f"Repeated record or inconsistent existing output: {p}")
    with p.open("xb") as f:
        np.save(f, y, allow_pickle=False)
    patient_known = patient is not None and not pd.isna(patient) and bool(str(patient).strip())
    return dict(path=str(p.resolve()), source=SOURCES[dataset], dataset=dataset,
                record_id=f"{dataset}:{record}", patient_id=str(patient) if patient_known else "",
                group_is_record=not patient_known, fs=250, original_fs=fs, age=age, gender=gender,
                units="mv", raw_labels=labels, label_system=system, raw_path=str(raw_path),
                n_samples=y.shape[1], original_samples=x.shape[1], native_signal_sha256=digest(x, fs),
                signal_sha256=digest(y, 250), max_abs_mv=float(np.abs(y).max()),
                flat_leads=int((np.ptp(x, axis=1) == 0).sum()))

def challenge_read(header):
    import wfdb
    r = wfdb.rdheader(str(header.with_suffix("")))
    mat = header.with_suffix(".mat")
    # Explicit, release-specific exception: never infer a signal from a similar name.
    if header.name == "S23074.hea" and header.parent.name == "g13" and header.parent.parent.name == "ningbo":
        expected = "JS23074.mat"
        if r.record_name not in {"S23074", "JS23074"} or len(r.file_name) != 12 or set(r.file_name) != {expected}:
            raise ValueError("Ningbo S23074 header does not explicitly identify JS23074.mat; quarantine pair")
        mat = header.with_name(expected)
    x = calibrate(loadmat(mat)["val"], r.sig_name, r.adc_gain, r.baseline, r.units)
    if r.sig_len != x.shape[1]:
        raise ValueError("Header and signal lengths differ")
    info = {}
    for c in r.comments:
        if ":" in c:
            key, value = c.split(":", 1)
            info[key.strip().lower()] = value.strip()
    if not info.get("dx"):
        raise ValueError("Missing diagnostic codes")
    return x, float(r.fs), info.get("age", ""), info.get("sex", ""), info["dx"], mat

def prepare(raw, out, dataset, limit=None):
    raw, out = Path(raw).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    out.mkdir(parents=True)
    rows, errors, seen = [], [], set()
    attempted = 0

    def add(record, x, fs, age, gender, labels, system, raw_path, patient=None):
        rows.append(save_record(out, dataset, record, x, fs, age, gender, labels, system, raw_path, patient))

    if dataset == "sph":
        import h5py
        meta = pd.read_csv(raw / "metadata.csv", dtype=str, keep_default_na=False)
        required = {"ECG_ID", "Patient_ID", "Age", "Sex", "AHA_Code", "N"}
        if not required.issubset(meta.columns):
            raise ValueError(f"SPH metadata missing {required - set(meta.columns)}")
        meta["ECG_ID"] = meta.ECG_ID.str.replace(r"\.h5$", "", regex=True)
        meta = meta.set_index("ECG_ID", verify_integrity=True)
        archive = raw / "records.tar"
        # Stream without extracting an additional copy or trusting tar paths.
        with tarfile.open(archive, "r|*") as tar:
            for member in tar:
                if not member.isfile() or not member.name.lower().endswith(".h5"):
                    continue
                if limit is not None and attempted >= limit:
                    break
                attempted += 1
                record = Path(member.name).stem
                try:
                    if record in seen:
                        raise ValueError("Duplicate archive record ID")
                    seen.add(record)
                    m = meta.loc[record]
                    if member.size > 64 * 1024**2:
                        raise ValueError("Unexpectedly large HDF5 member")
                    with tar.extractfile(member) as f, h5py.File(io.BytesIO(f.read()), "r") as h:
                        # SPH release is 12 x L, in mV (torch-ecg SPH reader).
                        x = np.asarray(h["ecg"], dtype=np.float32)
                    if int(m["N"]) != x.shape[1] or not m["AHA_Code"].strip():
                        raise ValueError("Missing diagnoses or metadata length mismatch")
                    add(record, x, 500, m["Age"], m["Sex"], m["AHA_Code"], "AHA",
                        f"{archive}::{member.name}", m["Patient_ID"])
                except Exception as e:
                    errors.append(dict(record=record, error=f"{type(e).__name__}: {e}"))
        if limit is None:
            for record in sorted(set(meta.index) - seen):
                errors.append(dict(record=record, error="Metadata record absent from archive"))
    else:
        folder = raw / "training" / dataset
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for header in sorted(folder.rglob("*.hea")):
            if limit is not None and attempted >= limit:
                break
            attempted += 1
            record = header.stem
            try:
                if record in seen:
                    raise ValueError("Duplicate header record ID")
                seen.add(record)
                x, fs, age, gender, labels, mat = challenge_read(header)
                record = mat.stem
                # Record IDs are NOT asserted to be patient identifiers.
                add(record, x, fs, age, gender, labels, "SNOMED", mat)
            except Exception as e:
                errors.append(dict(record=record, error=f"{type(e).__name__}: {e}"))

    pd.DataFrame(rows, columns=FIELDS).to_csv(out / "inventory.csv", index=False)
    pd.DataFrame(errors, columns=["record", "error"]).to_csv(out / "errors.csv", index=False)
    expected = COUNTS[dataset] if limit is None else min(limit, COUNTS[dataset])
    report = dict(dataset=dataset, cohort_expected=COUNTS[dataset], expected=expected,
                  attempted=attempted, written=len(rows), errors=len(errors), pilot=limit is not None,
                  unknown_patient_ids=sum(r["group_is_record"] for r in rows),
                  complete=(attempted == expected and len(rows) == expected and not errors),
                  physical_units="mv", target_fs=250,
                  label_harmonization="NOT PERFORMED")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, help="raw/sph or raw/cinc2021")
    p.add_argument("--out", required=True, help="New dataset-specific output directory")
    p.add_argument("--dataset", choices=list(SOURCES), required=True)
    p.add_argument("--limit", type=int, help="Pilot record limit (not production)")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    if not prepare(args.raw, args.out, args.dataset, args.limit)["complete"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
