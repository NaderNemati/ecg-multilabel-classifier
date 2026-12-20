"""Build and audit an explicit record manifest from existing split CSVs.
No signal files are modified. Unknown labels are -1; patient IDs must be supplied
for publication-grade splits. Legacy labels are treated as observed only with
explicit confirmation of annotation coverage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold

SOURCE_ALIASES = {
    "chapman_ningbo": ("chapmanshaoxing_ningbo", "chapman", "ningbo"),
    "cpsc": ("cpsc_cpsc-extra", "cpsc"),
    "g12ec": ("g12ec", "georgia"),
    "ptb": ("ptb_ptbxl", "ptb-xl", "ptbxl", "ptb"),
    "sph": ("sph",),
    "incart": ("incart",),
}
META = ["path", "source", "patient_id", "record_id", "fs", "age", "gender", "units"]

def infer_source(value):
    parts = [p.lower() for p in Path(str(value)).parts]
    hits = [s for s, aliases in SOURCE_ALIASES.items()
            if any(p == a or p.startswith(a + "_") for p in parts for a in aliases)]
    if len(hits) != 1:
        raise ValueError(f"Cannot uniquely infer source from {value}; supply source column")
    return hits[0]

def label_columns(df):
    return [str(c) for c in df.columns if str(c).isdigit()]

def load_manifest(path):
    df = pd.read_csv(path, dtype={"patient_id": str, "record_id": str})
    labels = label_columns(df)
    if not labels or any(c not in df for c in META):
        raise ValueError("Manifest must contain path,source,patient_id,record_id,fs,age,gender,units and SNOMED columns")
    df[labels] = df[labels].fillna(-1)
    if not np.isin(df[labels].to_numpy(), [-1, 0, 1]).all():
        raise ValueError("Labels must be -1/0/1")
    if df[META[:4]].isna().any().any():
        raise ValueError("Missing record metadata")
    if df.path.duplicated().any() or df.record_id.duplicated().any():
        raise ValueError("Duplicate record IDs or paths")
    if (pd.to_numeric(df.fs, errors="coerce").isna() | (df.fs <= 0)).any():
        raise ValueError("Invalid sample rates")
    if not set(df.units).issubset({"mv", "arbitrary"}):
        raise ValueError("units must be mv or arbitrary")
    return df, labels

def resolve_path(old, root, index):
    p = Path(str(old))
    if p.is_file() and p.resolve().is_relative_to(root):
        return p.resolve()
    matches = index.get(p.name, [])
    if not matches:
        matches = index.get(p.stem + "_preprocessed" + p.suffix, [])
    if len(matches) > 1:
        # Prefer matching source and suffix. Never select arbitrarily.
        try:
            s = infer_source(old)
            matches = [m for m in matches if infer_source(m) == s]
        except ValueError:
            pass
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve {old}: {len(matches)} candidate paths")
    return matches[0]

def build(csvs, data_root, units, allow_record_groups, coverage=None, assume_complete=False, fs_override=None):
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Missing data root: {root}")
    index = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".mat", ".h5", ".npy", ".npz"}:
            index.setdefault(p.name, []).append(p.resolve())
    frames = [pd.read_csv(p, dtype={"patient_id": str, "record_id": str}) for p in csvs]
    if not frames:
        raise ValueError("No CSV input")
    common = set(label_columns(frames[0]))
    if not common or any(set(label_columns(d)) != common for d in frames):
        raise ValueError("Input CSVs must have identical explicit SNOMED label schemas")
    labels = label_columns(frames[0])
    df = pd.concat(frames, ignore_index=True)
    for c in ["path", "fs", "age", "gender"]:
        if c not in df:
            raise ValueError(f"Missing column {c}")
    cache = {p: str(resolve_path(p, root, index)) for p in df.path.unique()}
    df["path"] = df.path.map(cache)
    if fs_override is not None:
        df["fs"] = fs_override
    # Prefer verifying the preprocessed header rather than silently resampling twice.
    for path, fs in df[["path","fs"]].drop_duplicates().itertuples(index=False,name=None):
        header = Path(path).with_suffix(".hea")
        if header.exists():
            actual = float(header.read_text(errors="replace").splitlines()[0].split()[2].split("/")[0])
            if not np.isclose(float(fs), actual):
                raise ValueError(f"CSV fs {fs} does not match header fs {actual}: {path}; verify and use --fs-override if appropriate")
    df["fs"] = pd.to_numeric(df.fs,errors="raise")
    if "source" not in df:
        df["source"] = df.path.map(infer_source)
    if "patient_id" not in df:
        df["patient_id"] = None
    missing = df.patient_id.isna() | (df.patient_id.astype(str).str.strip() == "")
    if missing.any() and not allow_record_groups:
        raise ValueError("Patient IDs missing; obtain patient mapping or explicitly use --allow-record-groups for exploratory runs")
    df["record_id"] = df.source.astype(str) + ":" + df.path.map(lambda p: Path(p).stem)
    df.loc[missing, "patient_id"] = df.loc[missing, "record_id"]
    df["group_is_record"] = missing
    df["units"] = units
    df[labels] = df[labels].fillna(-1)
    if coverage is not None:
        for s in df.source.unique():
            if s not in coverage:
                raise ValueError(f"No label coverage specified for {s}")
            unsupported = [l for l in labels if l not in coverage[s]]
            # Positive annotations remain known; undeclared negatives become unknown.
            df.loc[df.source == s, unsupported] = df.loc[df.source == s, unsupported].replace(0, -1)
    elif not assume_complete:
        raise ValueError("Supply --coverage-json or explicitly --assume-complete for exploratory legacy labels")
    keep = META + ["group_is_record"] + labels
    df = df[keep]
    # The same recordings in legacy repeat splits must agree exactly.
    conflicts = df.groupby("path")[keep[1:]].nunique(dropna=False).max(axis=1)
    if (conflicts > 1).any():
        raise ValueError("Conflicting metadata or labels across legacy CSVs")
    return df.drop_duplicates("path").sort_values("record_id").reset_index(drop=True)

def assign_folds(df, labels, seed=123, k=5):
    """Patient-grouped, source-stratified approximate multilabel stratification.
    Stratify on source and label signature where sufficiently supported,
    otherwise source only; never split a group. Not exact iterative stratification."""
    if k < 3:
        raise ValueError("At least 3 folds required")
    groups = df.source.astype(str) + ":" + df.patient_id.astype(str)
    if groups.nunique() < k:
        raise ValueError("Too few independent groups")
    sig = df[labels].eq(1).astype(int).astype(str).agg("".join, axis=1)
    strata = df.source.astype(str) + ":" + sig
    counts = pd.DataFrame({"stratum": strata, "group": groups}).drop_duplicates().groupby("stratum").size()
    strata = strata.where(strata.map(counts) >= k, df.source.astype(str))
    folds = np.full(len(df), -1)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (_, ix) in enumerate(cv.split(df, strata, groups)):
        folds[ix] = fold
    if np.any(folds < 0) or any(pd.Series(folds).value_counts().reindex(range(k), fill_value=0) == 0):
        raise ValueError("Empty CV fold")
    return folds

def split(df, labels, protocol, fold, seed=123):
    if protocol == "cv":
        if "fold" not in df:
            df = df.assign(fold=assign_folds(df, labels, seed))
        test = df.fold == fold
        val = df.fold == ((fold + 1) % 5)
    elif protocol == "loso":
        sources = sorted(df.source.unique())
        if not 0 <= fold < len(sources):
            raise ValueError(f"Fold must be 0..{len(sources)-1}")
        test = df.source == sources[fold]
        dev = df.loc[~test].copy()
        inner = assign_folds(dev, labels, seed)
        val = df.index.isin(dev.index[inner == 0])
    else:
        raise ValueError(protocol)
    sets = [df.loc[~test & ~val].copy(), df.loc[val].copy(), df.loc[test].copy()]
    groups = [set(d.source.astype(str) + ":" + d.patient_id.astype(str)) for d in sets]
    for i, d in enumerate(sets):
        if d.empty: raise ValueError("Empty partition")
        for j in range(i):
            if groups[i] & groups[j]: raise ValueError("Patient group leakage")
    return sets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--units", required=True, choices=["mv", "arbitrary"])
    parser.add_argument("--coverage-json")
    parser.add_argument("--fs-override",type=float,help="Confirmed sampling rate of existing preprocessed signals")
    parser.add_argument("--assume-complete", action="store_true")
    parser.add_argument("--allow-record-groups", action="store_true")
    args = parser.parse_args()
    coverage = json.loads(Path(args.coverage_json).read_text()) if args.coverage_json else None
    df = build(args.csv, args.data_root, args.units, args.allow_record_groups, coverage, args.assume_complete, args.fs_override)
    labels = label_columns(df)
    df["fold"] = assign_folds(df, labels)
    df["annotation_assumed_complete"] = args.assume_complete and coverage is None
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    df.to_csv(out, index=False)
    report = {"records": len(df), "record_groups": int(df.group_is_record.sum()),
              "units": args.units, "assume_complete": args.assume_complete,
              "labels": labels, "sources": df.source.value_counts().to_dict(),
              "folds": df.fold.value_counts().to_dict(),
              "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
              "positive_by_source": df.groupby("source")[labels].agg(lambda x: int((x == 1).sum())).to_dict(),
              "unknown_by_source": df.groupby("source")[labels].agg(lambda x: int((x == -1).sum())).to_dict()}
    out.with_suffix(".audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
