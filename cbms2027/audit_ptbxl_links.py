"""Verify candidate Challenge PTB-XL ↔ original PTB-XL v1.0.1 patient links.

Only records whose checksum-verified physical 12-lead waveforms agree are
marked verified. Numeric identifier correspondence alone is not evidence.
A sample audit does not authorize applying a mapping to untested records.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import numpy as np
import pandas as pd
from .download_cinc_https import inventory, sha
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


def audit(cinc, metadata, out, limit=24, seed=123):
    import requests
    import wfdb
    cinc,metadata,out=map(lambda p:Path(p).resolve(),(cinc,metadata,out))
    if limit < 0: raise ValueError("limit must be >=0; zero means all available")
    original=sums(metadata/"SHA256SUMS.txt")
    if sha(metadata/"ptbxl_database.csv") != original["ptbxl_database.csv"]:
        raise ValueError("Original metadata checksum mismatch")
    meta=pd.read_csv(metadata/"ptbxl_database.csv",dtype={"patient_id":str})
    if len(meta)!=21837 or meta.patient_id.isna().any():
        raise ValueError("Invalid PTB-XL v1.0.1 metadata")
    meta=meta.set_index("ecg_id",verify_integrity=True)
    expected=inventory((cinc/"SHA256SUMS.txt").read_text().splitlines(),["ptb-xl"])["ptb-xl"]
    candidates=[rel for rel in sorted(expected) if rel.endswith(".hea")
                and (cinc/rel).is_file()
                and (cinc/str(PurePosixPath(rel).with_suffix(".mat"))).is_file()]
    if not candidates: raise ValueError("No complete local Challenge PTB-XL pairs")
    if limit and len(candidates)>limit:
        chosen=np.random.default_rng(seed).choice(len(candidates),size=limit,replace=False)
        candidates=[candidates[i] for i in sorted(chosen)]
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    with requests.Session() as session:
        for i,rel in enumerate(candidates,1):
            record=PurePosixPath(rel).stem
            row={"record_id":f"ptb-xl:{record}","candidate_original_ecg_id":None,
                 "patient_id":None,"strat_fold":None,"verified":False,
                 "max_abs_difference_mv":None,"rmse_mv":None,"error":""}
            try:
                match=re.fullmatch(r"HR(\d{5})",record)
                if not match: raise ValueError("Unexpected Challenge identifier")
                ecg_id=int(match[1])
                row["candidate_original_ecg_id"]=ecg_id
                m=meta.loc[ecg_id]
                stem=str(m.filename_hr)
                if not re.fullmatch(r"records500/\d{5}/\d{5}_hr",stem) or not stem.endswith(f"/{ecg_id:05d}_hr"):
                    raise ValueError("Original metadata file path inconsistent with ID")
                for ext in (".hea",".mat"):
                    cpath=PurePosixPath(rel).with_suffix(ext)
                    if sha(cinc/str(cpath))!=expected[str(cpath)]:
                        raise ValueError("Challenge file checksum mismatch")
                for ext in (".hea",".dat"):
                    origrel=stem+ext
                    dest=out/"original"/origrel
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    r=session.get(S3+origrel,timeout=(15,60))
                    r.raise_for_status()
                    if hashlib.sha256(r.content).hexdigest()!=original[origrel]:
                        raise ValueError("Original waveform checksum mismatch")
                    dest.write_bytes(r.content)
                x,fs,*_=challenge_read(cinc/rel)
                record_wf=wfdb.rdrecord(str(out/"original"/stem),physical=False)
                y=calibrate(record_wf.d_signal.T,record_wf.sig_name,record_wf.adc_gain,
                            record_wf.baseline,record_wf.units)
                row.update(compare(x,fs,y,float(record_wf.fs)))
                if row["verified"]:
                    row["patient_id"]="ptb-xl:"+str(m.patient_id)
                    row["strat_fold"]=int(m.strat_fold)
                else:
                    row["error"]="Canonical physical signals differ"
            except Exception as e:
                row["error"]=f"{type(e).__name__}: {e}"
            rows.append(row)
            if i%100==0 or i==len(candidates):
                print(f"{i}/{len(candidates)} audited; verified={sum(r['verified'] for r in rows)}",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/"links_audit.csv",index=False)
    df.loc[df.verified,["record_id","patient_id","strat_fold"]].to_csv(out/"verified_links.csv",index=False)
    report={"attempted":len(df),"verified":int(df.verified.sum()),"unverified":int((~df.verified).sum()),
            "complete_expected_cohort":len(df)==21837 and bool(df.verified.all()),
            "note":"Only rows in verified_links.csv are authorized for patient-ID attachment; untested IDs remain unknown."}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cinc",required=True)
    p.add_argument("--metadata",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--limit",type=int,default=24)
    p.add_argument("--seed",type=int,default=123)
    a=p.parse_args()
    audit(a.cinc,a.metadata,a.out,a.limit,a.seed)


if __name__=="__main__":
    main()
