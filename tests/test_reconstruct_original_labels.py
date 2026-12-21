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

def test_flat_exclusion_requires_native_constant_leads():
    import numpy as np
    from cbms2027.reconstruct_original_labels import all_leads_constant
    x=np.repeat(np.arange(12)[:,None],10,axis=1).astype(float)
    assert all_leads_constant(x)  # offsets can differ by lead
    x[0,3] += 1
    assert not all_leads_constant(x)
    x[0,3] = np.nan
    assert not all_leads_constant(x)
    assert not all_leads_constant(np.zeros((12,1)))
    assert not all_leads_constant(np.zeros((11,10)))

def test_exclusion_rejects_unapproved_failure():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from cbms2027.reconstruct_original_labels import audit_flat_exclusions
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        pd.DataFrame([{"record":"Q0400","error":"ValueError: All leads constant"},
                      {"record":"OTHER","error":"ValueError: All leads constant"}]).to_csv(path/"errors.csv",index=False)
        r=dict(dataset="cpsc_2018_extra",complete=False,pilot=False,cohort_expected=3453,expected=3453,attempted=3453,written=3451,errors=2)
        try:
            audit_flat_exclusions(path,path,r,3453)
        except ValueError as e:
            assert "Unapproved" in str(e)
        else:
            raise AssertionError("Unexpected exclusion accepted")

def test_audit_exclusions_rechecks_bytes_and_flatness():
    import hashlib
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from unittest.mock import patch
    import numpy as np
    from scipy.io import savemat
    from cbms2027.reconstruct_original_labels import audit_flat_exclusions
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        raw=root/"raw/cinc2021_https"
        prep=root/"prep"
        prep.mkdir()
        entries={}
        flat=np.zeros((12,10))
        for record in ("Q0400","Q2961","Q0001"):
            stem=f"training/cpsc_2018_extra/g1/{record}"
            h=raw/(stem+".hea")
            h.parent.mkdir(parents=True,exist_ok=True)
            h.write_text(record)
            savemat(raw/(stem+".mat"),{"val":flat})
            for suffix in (".hea",".mat"):
                rel=stem+suffix
                entries[rel]=hashlib.sha256((raw/rel).read_bytes()).hexdigest()
        (raw/"SHA256SUMS.txt").write_text("fixture")
        pd.DataFrame([{"record":r,"error":"ValueError: All leads constant"} for r in ("Q0400","Q2961")]).to_csv(prep/"errors.csv",index=False)
        report=dict(dataset="cpsc_2018_extra",complete=False,pilot=False,cohort_expected=3,expected=3,attempted=3,written=1,errors=2)
        def read(header):
            return flat,500,None,None,"426783006",header.with_suffix(".mat")
        with patch("cbms2027.download_cinc_https.inventory",return_value={"cpsc_2018_extra":entries}), patch("cbms2027.prepare_signals.challenge_read",side_effect=read):
            exclusions,ids=audit_flat_exclusions(root,prep,report,3)
            assert len(exclusions)==2 and ids=={"cpsc_2018_extra:Q0001"}
            assert all(e["constant_leads"]==12 for e in exclusions)
            (raw/"training/cpsc_2018_extra/g1/Q0400.hea").write_text("corrupted")
            try:
                audit_flat_exclusions(root,prep,report,3)
            except ValueError as e:
                assert "checksum mismatch" in str(e)
            else:
                raise AssertionError("Corruption accepted")
