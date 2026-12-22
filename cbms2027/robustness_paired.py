"""Exploratory paired cluster bootstrap of the original audited five-fold runs.

Exact signal identities and known source/patient groups define connected
components. Unknown patient IDs are record proxies, not verified patients.
The known-identity sensitivity subset uses the same component graph.
Intervals condition on existing trained models, folds and label policy.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .manifest import load_manifest
from .cv_paired import ap_plan, weighted_ap, load_oof
from .robustness import MODELS, HASHES, check_groups, require
from .audit_full_runs import sha


def components(d):
    check_groups(d, 'fold')
    for h in HASHES:
        require(d.groupby(h).source.nunique().le(1).all(), 'Cross-source hash overlap')
    parent=np.arange(len(d))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=int(parent[i])
        return i
    for keys in (['source','patient_id'], *HASHES):
        for ix in d.groupby(keys,sort=False).indices.values():
            if len(ix)>1:
                a=find(int(ix[0]))
                for i in ix[1:]:
                    b=find(int(i))
                    if a!=b: parent[b]=a
    return np.array([find(i) for i in range(len(d))],dtype=int)


def paired_subset(d, y, probs, roots, labels, mask, iterations, seed):
    d=d.loc[mask].copy()
    y=y[mask]
    groups, keys=pd.factorize(roots[mask],sort=True)
    d['component']=groups
    require(d.groupby('component').source.nunique().le(1).all(), 'Mixed source component')
    require(d.groupby('component').fold.nunique().le(1).all(), 'Mixed fold component')
    first=d.drop_duplicates('component')
    strata=[g.component.to_numpy(dtype=int) for _,g in first.groupby(['source','fold'])]
    valid=[i for i in range(len(labels)) if np.any(y[:,i]==1) and np.any(y[:,i]==0)]
    require(valid, 'No supported classes')
    plans={n:[ap_plan(y[:,i],p[mask,i],groups) for i in valid] for n,p in probs.items()}
    def macro(n,w):
        v=[weighted_ap(plan,w) for plan in plans[n]]
        return None if any(x is None for x in v) else float(np.mean(v))
    point={n:macro(n,np.ones(len(keys),dtype=int)) for n in MODELS}
    rng=np.random.default_rng(seed)
    draws=[]
    for i in range(iterations):
        w=np.zeros(len(keys),dtype=int)
        for g in strata:
            w[g]=np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g))
        m={n:macro(n,w) for n in MODELS}
        if all(v is not None for v in m.values()):
            draws.append([m[MODELS[2]]-m[n] for n in MODELS[:2]])
        if (i+1)%100==0: print('bootstrap',len(d),i+1,'/',iterations,flush=True)
    require(draws, 'No valid bootstrap draws')
    return {'records':len(d),'clusters':len(keys),'labels':[labels[i] for i in valid],
            'valid_draws':len(draws),'requested_draws':iterations,'pooled_ap':point,
            'contrasts':[{'baseline':n,'candidate':MODELS[2],
                          'delta_ap':point[MODELS[2]]-point[n],
                          'percentile_95':np.quantile(np.asarray(draws)[:,j],[.025,.975]).tolist()}
                         for j,n in enumerate(MODELS[:2])]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--labels-file',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=1000)
    a=p.parse_args()
    require(a.iterations>0 and not a.out.exists(),'Invalid output/iterations')
    d,_=load_manifest(a.manifest)
    labels=json.loads(a.labels_file.read_text())
    require(len(d)==103438 and len(labels)==17,'Incorrect cohort')
    require(sha(a.manifest)==json.loads((a.manifest.parent/'report.json').read_text())['manifest_sha256'],'Manifest mismatch')
    y=d[labels].to_numpy()
    roots=components(d)
    probs={n:load_oof(a.manifest,labels,a.root,n,123,d,True)[0] for n in MODELS}
    known=d.group_is_record.astype(str).str.lower().isin(['false','0']).to_numpy()
    result={'manifest_sha256':sha(a.manifest),'training_seed':123,'bootstrap_seed':2027,
            'policy':'Source/fold stratified connected-component bootstrap; full sample includes record proxies. Known identity subset is sensitivity only. Fixed models, no retraining uncertainty; historical retrospective labels; descriptive unadjusted intervals.',
            'full_exploratory':paired_subset(d,y,probs,roots,labels,np.ones(len(d),dtype=bool),a.iterations,2027),
            'known_identity_sensitivity':paired_subset(d,y,probs,roots,labels,known,a.iterations,2028)}
    with a.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
