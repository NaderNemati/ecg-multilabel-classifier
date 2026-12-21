import hashlib
import pandas as pd
from cbms2027.repair_original_folds import repair, HASHES

def h(s):
    return hashlib.sha256(s.encode()).hexdigest()

def fixture():
    rows=[]
    for f in range(5):
        for i in range(10):
            rid=f"{f}-{i}"
            rows.append(dict(record_id=rid,path=rid,source="s"+str(i%2),patient_id=rid,
                             fold=f,native_signal_sha256=h(rid),signal_sha256=h(rid),
                             **{"101":i%2,"102":(i//2)%2}))
    return pd.DataFrame(rows)

def test_transitive_cross_source_fold_repair():
    d=fixture()
    d.loc[10,HASHES[0]]=d.loc[0,HASHES[0]]
    d.loc[21,HASHES[1]]=d.loc[10,HASHES[1]]
    d.loc[31,"patient_id"]=d.loc[21,"patient_id"]
    fixed,r=repair(d,["101","102"])
    assert fixed.set_index("record_id").loc[["0-0","1-0","2-1","3-1"],"fold"].nunique()==1
    assert len(fixed)==len(d) and r["records_moved"]>0
    assert all(v==0 for v in r["after"]["exact_duplicate_groups_across_folds"].values())
    assert r["after"]["patient_group_crossings"]==0
    assert fixed.drop(columns="fold").equals(d.sort_values("record_id").reset_index(drop=True).drop(columns="fold"))
    assert repair(d.sample(frac=1,random_state=9),["101","102"])[0].equals(fixed)

def test_no_crossings_no_moves():
    d=fixture()
    fixed,r=repair(d,["101","102"])
    assert r["records_moved"]==0
    assert fixed.equals(d.sort_values("record_id").reset_index(drop=True))
