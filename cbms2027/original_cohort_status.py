"""Read-only readiness audit for the 8 releases used in the original STAR manuscript."""
import argparse
import json
from pathlib import Path

EXPECTED = {"ptb":516, "ptb-xl":21837, "cpsc_2018":6877,
            "cpsc_2018_extra":3453, "georgia":10344,
            "chapman_shaoxing":10247, "ningbo":34905, "sph":25770}
PUBLISHED_FILTERED = 103438

def status(root):
    root = Path(root)
    rows = []
    for dataset, expected in EXPECTED.items():
        name = "full_ptbxl" if dataset=="ptb-xl" else f"full_{dataset}"
        report = root/"preprocessed"/name/"report.json"
        prep = json.loads(report.read_text()) if report.exists() else {}
        download = root/"raw/cinc2021_https/.download_status"/f"{dataset}.json"
        dl = json.loads(download.read_text()) if download.exists() else {}
        complete = (prep.get("dataset")==dataset and prep.get("complete") is True
                    and prep.get("written")==expected and prep.get("pilot") is False)
        verified = dl.get("verified_files")
        if complete and verified is None:
            # Earlier downloader had no checkpoint; no checksum assertion is inferred here.
            dl_text = "prepared (no checkpoint)"
        elif verified is None:
            dl_text = "not reported"
        else:
            dl_text = f"{verified}/{2*expected} files"
        rows.append({"dataset":dataset,"expected_records":expected,"download":dl_text,
                     "written":prep.get("written",0),"preprocessing_complete":complete})
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    a=p.parse_args()
    rows=status(a.root)
    print(f"{'Dataset':23} {'Expected':>9} {'Download':>27} {'Prepared':>9} {'Complete':>10}")
    for r in rows:
        print(f"{r['dataset']:23} {r['expected_records']:9d} {r['download']:>27} {r['written']:9d} {str(r['preprocessing_complete']):>10}")
    print("Raw target:",sum(EXPECTED.values()))
    print("Prepared:",sum(r["written"] for r in rows))
    print("Published filtered cohort reference:",PUBLISHED_FILTERED)
    print("All raw cohorts prepared:",all(r["preprocessing_complete"] for r in rows))
    print("Original label configuration and original eligible split still require verification.")
if __name__=="__main__":
    main()
