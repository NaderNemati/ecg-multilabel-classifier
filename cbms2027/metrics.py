"""Metrics with explicit missing-label and unsupported-class handling."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-80,80)))

def ece(y, p, bins=10):
    y,p=np.asarray(y),np.asarray(p)
    if not len(y): return None
    ids=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(np.mean(ids==i)*abs(p[ids==i].mean()-y[ids==i].mean())
                     for i in range(bins) if np.any(ids==i)))

def scores(y, p, labels, thresholds=None):
    y,p=np.asarray(y),np.asarray(p)
    thresholds=np.asarray(thresholds if thresholds is not None else np.full(y.shape[1],.5))
    per={}
    for i,c in enumerate(labels):
        known=y[:,i]>=0
        t,s=y[known,i],p[known,i]
        pos=int((t==1).sum()); neg=int((t==0).sum())
        a={"positive":pos,"negative":neg,"unknown":int((~known).sum()),
           "ap":None,"auc":None,"f1":None,"sensitivity":None,"specificity":None,"brier":None,"ece":None}
        if pos and neg:
            pred=s>=thresholds[i]
            a.update(ap=float(average_precision_score(t,s)), auc=float(roc_auc_score(t,s)),
                     f1=float(f1_score(t,pred,zero_division=0)),
                     sensitivity=float(pred[t==1].mean()), specificity=float((~pred[t==0]).mean()),
                     brier=float(np.mean((s-t)**2)),ece=ece(t,s))
        per[c]=a
    out={"per_class":per,"valid_classes":[c for c,a in per.items() if a["auc"] is not None]}
    for m in ["ap","auc","f1","brier","ece","sensitivity","specificity"]:
        v=[a[m] for a in per.values() if a[m] is not None]
        out["macro_"+m]=float(np.mean(v)) if v else None
    k=y>=0
    out["micro_ap"]=float(average_precision_score(y[k],p[k])) if np.unique(y[k]).size==2 else None
    out["micro_auc"]=float(roc_auc_score(y[k],p[k])) if np.unique(y[k]).size==2 else None
    out["micro_ece"]=ece(y[k],p[k])
    out["micro_brier"]=float(np.mean((p[k]-y[k])**2)) if k.any() else None
    return out

def fit_thresholds(y,p):
    thresholds=[]
    for i in range(y.shape[1]):
        k=y[:,i]>=0
        t,s=y[k,i],p[k,i]
        if np.unique(t).size!=2: thresholds.append(.5); continue
        grid=np.linspace(.05,.95,19)
        best=max(grid,key=lambda v:(f1_score(t,s>=v,zero_division=0),-abs(v-.5)))
        thresholds.append(float(best))
    return thresholds
