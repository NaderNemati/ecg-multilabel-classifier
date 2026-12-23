"""Small deterministic tests for ROC output geometry and exact AUC exports."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cbms2027.multiseed_final import roc_data, plot_roc, SEEDS
from cbms2027.visualize_cv_roc import plot_roc as plot_empirical
from cbms2027.roc_layout import plot_paired_roc


def fixture():
    # Synthetic test values only; not a manuscript or study result.
    y=np.array([[0,1],[1,1],[1,0],[0,0],[1,1],[0,0]])
    p=np.array([[.15,.85],[.70,.40],[.70,.20],[.40,.10],[.90,.75],[.50,.65]])
    return y,p


def test_empirical_and_seed_mean_exports(tmp_path):
    y,p=fixture()
    expected=[roc_auc_score(y[:,j],p[:,j]) for j in range(2)]
    expected+=[np.mean(expected),roc_auc_score(y.ravel(),p.ravel())]
    rows=plot_empirical([("Fold 1",y,p)],["a","b"],tmp_path)
    assert np.allclose([r["auroc"] for r in rows],expected,atol=1e-12)
    z=np.load(tmp_path/"figure9_empirical_curves.npz")
    assert set(z["labels"])=={"a","b","macro","micro"}
    panel=[roc_data(y,p) for _ in SEEDS]
    plot_roc({"Fold 1":panel},["a","b"],tmp_path,stem="test_roc")
    assert (tmp_path/"test_roc.pdf").stat().st_size>0
    table=pd.read_csv(tmp_path/"test_roc_auc_by_seed.csv")
    assert np.allclose(table.auc.to_numpy(),np.tile(expected,len(SEEDS)))
    z=np.load(tmp_path/"test_roc_aggregate_curves.npz")
    assert z["Fold 1_tpr_by_seed"].shape==(3,4,2001)


def test_invalid_path_rejected(tmp_path):
    try:
        plot_paired_roc({"Fold 1":{"paths":[([0,1],[1,0])]*3,
                                      "auc":np.array([.5,.5,.5])}},["a"],tmp_path)
    except ValueError as exc:
        assert "malformed ROC path" in str(exc)
    else:
        raise AssertionError("Invalid path was accepted")
