"""Download only the required native Challenge 2021 release files from public S3.

Uses unsigned requests to the official AWS Open Data mirror, with bounded
concurrency and atomic file publication. Size checks permit resumption; verify
the official SHA256SUMS independently before production preprocessing.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import time

BUCKET = "physionet-open"
PREFIX = "challenge-2021/1.0.3/"
DATASETS = ("cpsc_2018", "cpsc_2018_extra", "chapman_shaoxing", "ningbo",
            "georgia", "ptb", "ptb-xl")
METADATA = ("LICENSE.txt", "RECORDS", "SHA256SUMS.txt")

def destination(root, key):
    if not key.startswith(PREFIX):
        raise ValueError(f"Outside release: {key}")
    rel = PurePosixPath(key[len(PREFIX):])
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe key: {key}")
    return root.joinpath(*rel.parts)

def fetch(client, root, key, size):
    path = destination(root, key)
    if path.is_file() and path.stat().st_size == size:
        return "existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".s3part")
    for attempt in range(3):
        try:
            response = client.get_object(Bucket=BUCKET, Key=key)
            written = 0
            with response["Body"] as body, part.open("wb") as out:
                for chunk in body.iter_chunks(chunk_size=1024*1024):
                    written += out.write(chunk)
            if written != size:
                raise IOError(f"Expected {size}, got {written} for {key}")
            part.replace(path)
            return "downloaded"
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)

def download(root, workers, datasets):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    client = boto3.client("s3", region_name="us-east-1",
                         config=Config(signature_version=UNSIGNED,
                                       max_pool_connections=workers,
                                       retries={"max_attempts": 5, "mode": "standard"},
                                       connect_timeout=15, read_timeout=60))
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in METADATA:
        key = PREFIX + name
        head = client.head_object(Bucket=BUCKET, Key=key)
        print(name, fetch(client, root, key, head["ContentLength"]), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset in datasets:
            prefix = PREFIX + "training/" + dataset + "/"
            counts = {"existing": 0, "downloaded": 0}
            n = 0
            paginator = client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
                files = [(o["Key"], o["Size"]) for o in page.get("Contents", [])
                         if o["Key"].endswith((".hea", ".mat", "/RECORDS"))]
                for result in pool.map(lambda item: fetch(client, root, *item), files):
                    counts[result] += 1
                    n += 1
                    if n % 1000 == 0:
                        print(dataset, n, counts, flush=True)
            if n == 0:
                raise RuntimeError(f"No training objects found at {prefix}; verify release path")
            print(f"COMPLETE {dataset}: {n} files {counts}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    download(args.out, args.workers, args.datasets)

if __name__ == "__main__":
    main()
