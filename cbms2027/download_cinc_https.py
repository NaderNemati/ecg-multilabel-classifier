"""Resumable, checksum-verified download of selected Challenge 2021 v1.0.3 signals.

Uses the official release SHA256SUMS.txt as the URL inventory. Never downloads
participant submissions, papers or the unused INCART dataset.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path, PurePosixPath
import re
import threading
import time
from urllib.parse import quote

BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
EXPECTED = {"ptb": 516, "ptb-xl": 21837, "cpsc_2018": 6877,
            "cpsc_2018_extra": 3453, "georgia": 10344,
            "chapman_shaoxing": 10247, "ningbo": 34905}
LOCAL = threading.local()
# The published 1.0.3 checksum manifest contains this exact spelling mismatch.
NINGBO_HEADER = "training/ningbo/g13/S23074"
NINGBO_SIGNAL = "training/ningbo/g13/JS23074"

def inventory(lines, datasets):
    result = {d: {} for d in datasets}
    for line in lines:
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+?)\s*", line.strip())
        if not match:
            continue
        checksum, name = match.groups()
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe manifest path: {name}")
        parts = p.parts
        if len(parts) != 4 or parts[0] != "training" or parts[1] not in result:
            continue
        if p.suffix not in {".mat", ".hea"}:
            continue
        if str(p) in result[parts[1]]:
            raise ValueError(f"Duplicate manifest entry: {p}")
        result[parts[1]][str(p)] = checksum.lower()
    for dataset, files in result.items():
        headers = {str(PurePosixPath(p).with_suffix("")) for p in files if p.endswith(".hea")}
        signals = {str(PurePosixPath(p).with_suffix("")) for p in files if p.endswith(".mat")}
        header_only, signal_only = headers-signals, signals-headers
        known_alias = (dataset == "ningbo" and header_only == {NINGBO_HEADER}
                       and signal_only == {NINGBO_SIGNAL})
        if len(headers) != EXPECTED[dataset] or len(signals) != EXPECTED[dataset] or (headers != signals and not known_alias):
            raise ValueError(f"{dataset}: expected {EXPECTED[dataset]} paired records, got {len(headers)} headers and {len(signals)} signals; unmatched headers={sorted(header_only)[:10]}, unmatched signals={sorted(signal_only)[:10]}")
        if known_alias:
            print("Ningbo: published S23074.hea / JS23074.mat anomaly; downloading both unchanged. Header reference must be validated during preprocessing.", flush=True)
    return result

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def session():
    import requests
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session

def get(root, rel, checksum=None):
    path = root / rel
    if checksum and path.is_file() and sha(path) == checksum:
        return "verified_existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".httppart")
    for attempt in range(5):
        try:
            with session().get(BASE + quote(rel, safe="/"), stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                if "text/html" in response.headers.get("content-type", "").lower():
                    raise IOError(f"Unexpected HTML for {rel}")
                digest = hashlib.sha256()
                with part.open("wb") as out:
                    for chunk in response.iter_content(1024*1024):
                        if chunk:
                            out.write(chunk)
                            digest.update(chunk)
            if checksum and digest.hexdigest() != checksum:
                raise IOError(f"SHA256 mismatch: {rel}")
            part.replace(path)
            return "downloaded"
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)

def download(root, datasets, workers, reuse_metadata=False):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Re-download the small release metadata to avoid trusting partial old copies.
    for name in ("SHA256SUMS.txt", "LICENSE.txt", "RECORDS"):
        if reuse_metadata and (root / name).is_file() and (root / name).stat().st_size:
            print(name, "existing release metadata", flush=True)
        else:
            print(name, get(root, name), flush=True)
    files = inventory((root / "SHA256SUMS.txt").read_text().splitlines(), datasets)
    for dataset, entries in files.items():
        print(f"START {dataset}: {len(entries)} signal/header files", flush=True)
        counts = {"verified_existing": 0, "downloaded": 0}
        items = sorted(entries.items())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Limit queued work; each file is published only after hash matches.
            for start in range(0, len(items), 256):
                batch = items[start:start+256]
                for result in pool.map(lambda item: get(root, *item), batch):
                    counts[result] += 1
                print(f"{dataset} {sum(counts.values())}/{len(items)} {counts}", flush=True)
        print(f"COMPLETE {dataset}: {sum(counts.values())} verified files", flush=True)
    print("ALL REQUESTED DATASETS VERIFIED", flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    p.add_argument("--datasets", nargs="+", choices=list(EXPECTED), default=list(EXPECTED))
    p.add_argument("--reuse-metadata", action="store_true", help="Reuse previously downloaded release metadata; inventory counts are still checked")
    args = p.parse_args()
    download(args.out, args.datasets, args.workers, args.reuse_metadata)

if __name__ == "__main__":
    main()
