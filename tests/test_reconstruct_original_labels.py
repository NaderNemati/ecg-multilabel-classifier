import json
import pandas as pd
from cbms2027.reconstruct_original_labels import reconstruct, historical_codes, sph_codes, SR, PR, AVB
from cbms2027.harmonize_sph import LEGACY

def test_code_policy():
    assert AVB in historical_codes(PR)
    assert sph_codes("82;30+308", {"82": AVB, "30+308":"284470004"}) == ({AVB,"284470004"},False)
    assert sph_codes("1",{}) == (set(),True)
    assert sph_codes("146",{}) == (set(),False)

def test_reconstruct():
    rows=[]
    for source,dataset,patterns in [("sph","sph",["1","82","146"]),("ptb","ptb-xl",[SR,AVB,PR])]:
        for i in range(60):
            r=f"{dataset}:{i}"
            rows.append(dict(source=source,dataset=dataset,record_id=r,path=r,
                patient_id=None if dataset=="ptb-xl" else str(i//2),
                group_is_record=dataset=="ptb-xl",raw_labels=patterns[i%3],
                native_signal_sha256=r,signal_sha256=r))
    out,report=reconstruct(pd.DataFrame(rows),{"82":AVB},list(LEGACY),123)
    assert len(out)==100
    assert report["unknown_identity_record_proxies"]==60
    assert not report["publication_ready"]
    assert out.groupby(["source","patient_id"]).fold.nunique().max()==1
    assert out.loc[out.raw_labels=="1",SR].eq(1).all()
    assert out.loc[out.raw_labels==PR,AVB].eq(1).all()
    json.dumps(report)
