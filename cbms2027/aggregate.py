"""Aggregate completed runs without combining unlike masks or protocols."""
import argparse
from pathlib import Path
import pandas as pd
import json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    rows=[]
    for f in Path(a.root).rglob("test_metrics.json"):
        m=json.loads(f.read_text()); r=json.loads((f.parent/"run.json").read_text())
        if r["smoke"]: continue
        row=dict(experiment=f.parent.parent.parent.parent.name,protocol=r["protocol"],fold=r["fold"],
                 seed=r["seed"],exploratory=r.get("exploratory",True),manifest=r["manifest_sha256"],valid_classes=",".join(m["valid_classes"]),
                 source=",".join(r["test_sources"]))
        row.update({k:v for k,v in m.items() if isinstance(v,(float,int))})
        rows.append(row)
    if not rows: raise ValueError("No complete production runs")
    df=pd.DataFrame(rows)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out,index=False)
    cols=[c for c in ["macro_ap","macro_auc","micro_ap","micro_auc","macro_f1","micro_brier"] if c in df]
    print(df.groupby(["experiment","protocol","manifest"])[cols].agg(["mean","std","count"]).to_string())
if __name__=="__main__": main()
