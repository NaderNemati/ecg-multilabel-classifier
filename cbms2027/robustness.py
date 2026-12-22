"""Frozen-source evaluation and training-label permutation controls.

Uses the audited historical cohort, masks SPH SR (historically imputed), and
keeps the existing duplicate-safe validation pool from development sources.
No labels are harmonized using held-out annotations. Historical closed-world
negatives and unknown patient identities remain limitations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .manifest import load_manifest, split
from .metrics import scores, sigmoid
from .audit_full_runs import audit_run, sha

SOURCES = ('chapman_ningbo', 'cpsc', 'g12ec', 'ptb', 'sph')
MODELS = ('E10_physical_baseline', 'E11_physical_triangle', 'E12_physical_star')
SR = '426783006'
HASHES = ('native_signal_sha256', 'signal_sha256')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(p):
    return json.loads(p.read_text())


def save_json(p, x):
    with p.open('x') as f:
        json.dump(x, f, indent=2, allow_nan=False)


def check_groups(d, key):
    for k in (*HASHES, ['source', 'patient_id']):
        require(d.groupby(k, sort=False)[key].nunique().le(1).all(), f'Group crossing: {k} / {key}')


def support(d, labels):
    return {c: {'positive': int(d[c].eq(1).sum()), 'negative': int(d[c].eq(0).sum()),
                'unknown': int(d[c].eq(-1).sum())} for c in labels}


def common_classes(parts, labels):
    return [c for c in labels if all(g[c].eq(1).any() and g[c].eq(0).any() for g in parts)]


def base_clean(d, labels):
    require(SR in labels and len(labels) == 17, 'Expected historical 17-label schema')
    d = d.copy()
    # SPH has no directly harmonized SR labels in the original protocol.
    # Do not train or score against the globally fitted historical SR proxy.
    d.loc[d.source == 'sph', SR] = -1
    d['candidate_negative_policy'] = 'historical closed-world except SPH SR masked'
    return d


def source_manifest(d, held):
    require(held in SOURCES, 'Invalid source')
    x = d.copy()
    x['original_fold'] = x.fold
    # The trainer's CV fold 0 tests fold 0 and validates fold 1.  Preserve
    # original fold 0 as development validation, merge all other dev folds.
    x['fold'] = np.where(x.source == held, 0, np.where(x.original_fold == 0, 1, 2))
    check_groups(x, 'fold')
    require(set(x.loc[x.fold == 0, 'source']) == {held}, 'Invalid test source')
    require(held not in set(x.loc[x.fold != 0, 'source']), 'Held-out source in development')
    return x


def shuffled_manifest(d, labels, fold, permutation_seed=2027):
    x = d.copy()
    tr, va, te = split(x, labels, 'cv', fold)
    rng = np.random.default_rng(permutation_seed + fold)
    donor = rng.permutation(len(tr))
    x.loc[tr.index, labels] = tr[labels].to_numpy()[donor]
    require(np.array_equal(x.loc[va.index, labels], va[labels]) and
            np.array_equal(x.loc[te.index, labels], te[labels]), 'Control changed val/test')
    check_groups(x, 'fold')
    x['candidate_negative_policy'] = 'negative control: training target vectors randomly permuted; SPH SR masked before permutation'
    return x


def prepare(inp, out):
    d, _ = load_manifest(inp/'manifest.csv')
    labels = read_json(inp/'labels.json')
    fingerprint = sha(inp/'manifest.csv')
    require(fingerprint == read_json(inp/'report.json')['manifest_sha256'], 'Parent checksum mismatch')
    require(len(d)==103438 and set(d.source)==set(SOURCES) and set(d.fold)==set(range(5)), 'Unexpected cohort')
    check_groups(d, 'fold')
    for h in HASHES:
        require(d[h].astype(str).str.fullmatch('[0-9a-f]{64}').all(), 'Missing hash')
        require(d.groupby(h).source.nunique().le(1).all(), 'Cross-source exact duplicates')
    d = base_clean(d, labels)
    out.mkdir(parents=True, exist_ok=False)
    report = {'parent_manifest_sha256': fingerprint, 'records':len(d), 'labels':labels,
              'policy':'All 17 outputs retained. SPH SR unknown (-1); no globally imputed SR used. All historical records retained; closed-world other labels remain exploratory.',
              'validation':'Original fold 0 of development sources only; all held-out source records tested.', 'tasks':{}}
    for key, x, f in [(s, source_manifest(d,s),0) for s in SOURCES] + [(f'shuffle_{f}',shuffled_manifest(d,labels,f),f) for f in range(5)] + [(f'clean_{f}',d,f) for f in range(5)]:
        p = out/key; p.mkdir()
        parts = split(x,labels,'cv',f)
        x.to_csv(p/'manifest.csv',index=False)
        save_json(p/'labels.json',labels)
        info={'manifest_sha256':sha(p/'manifest.csv'), 'fold':f,
              'counts':dict(zip(('train','val','test'),map(len,parts))),
              'support':{n:support(g,labels) for n,g in zip(('train','val','test'),parts)},
              'evaluable_in_all_roles':common_classes(parts,labels)}
        require(info['evaluable_in_all_roles'], 'No jointly supported label')
        save_json(p/'report.json',info)
        report['tasks'][key]=info
        print(key, info['counts'], 'jointly evaluable:',len(info['evaluable_in_all_roles']),flush=True)
    save_json(out/'report.json',report)


def report(meta, root, out):
    require(not out.exists(), 'Output already exists')
    plan=read_json(meta/'report.json')
    rows=[]
    for key, info in plan['tasks'].items():
        path=meta/key/'manifest.csv'
        d,_=load_manifest(path); labels=read_json(meta/key/'labels.json')
        require(sha(path)==info['manifest_sha256'], 'Modified task manifest')
        f=info['fold']; check_groups(d,'fold')
        parts=split(d,labels,'cv',f)
        valid=common_classes(parts,labels)
        require(valid==info['evaluable_in_all_roles'], 'Support changed')
        for model in (MODELS if key in SOURCES else ('E12_physical_star',)):
            audit,y,z=audit_run(root/key,model,f,123,sha(path),d,labels)
            ids=[labels.index(c) for c in valid]
            saved=read_json(root/key/model/'cv'/f'fold_{f}'/'seed_123'/'test_metrics.json')
            m=scores(y[:,ids],sigmoid(z[:,ids]),valid,[saved['thresholds'][c] for c in valid])
            row={'task':key,'experiment':model,'records':len(y),'evaluable_labels':valid,
                 'macro_ap':m['macro_ap'],'macro_auc':m['macro_auc'],'macro_f1':m['macro_f1'],
                 'per_class':m['per_class'],'all_test_supported_metrics':audit['metrics']}
            rows.append(row)
            print(key,model,len(valid),f"AP={row['macro_ap']:.5f} AUC={row['macro_auc']:.5f}",flush=True)
    # Compare sources on the identical jointly supported label set as a separate summary.
    loso=[r for r in rows if r['task'] in SOURCES]
    shared=sorted(set.intersection(*(set(r['evaluable_labels']) for r in loso)))
    summary={model:{'source_mean_ap':float(np.mean([r['macro_ap'] for r in loso if r['experiment']==model])),
                    'shared_class_source_mean_ap':float(np.mean([r['per_class'][c]['ap'] for r in loso if r['experiment']==model for c in shared])) if shared else None}
             for model in MODELS}
    controls=[]
    for f in range(5):
        a=next(r for r in rows if r['task']==f'clean_{f}'); b=next(r for r in rows if r['task']==f'shuffle_{f}')
        shared_cv=set(a['evaluable_labels']) & set(b['evaluable_labels'])
        require(shared_cv, 'No shared control labels')
        controls.append({'fold':f,'labels':sorted(shared_cv),'clean_ap':float(np.mean([a['per_class'][c]['ap'] for c in sorted(shared_cv)])), 'shuffled_ap':float(np.mean([b['per_class'][c]['ap'] for c in sorted(shared_cv)]))})
    save_json(out,{'matched_controls':controls,'policy':plan['policy'],'shared_classes':shared,'summary':summary,'runs':rows,
                   'limitations':['Source-specific prevalence and label support differ','Unknown patient identities','No near-duplicate search','Historical closed-world negatives','One training seed; negative control paired with unshuffled masked CV models']})


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--input',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('report'); a.add_argument('--meta',type=Path,required=True); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='prepare': prepare(a.input,a.out)
    else: report(a.meta,a.root,a.out)

if __name__=='__main__': main()
