"""Supplemental saved-result commands; never trains or edits manuscript files."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

EXPECTED = '0c84c5812df2302f9061ca870ca01c6a8f69973b1be626c497f6345d4c7061ef'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(p, data):
    Path(p).write_text(json.dumps(data, indent=2), encoding='utf-8')

def corrected(m):
    if m['checkpoint_sha256'] != EXPECTED:
        raise ValueError('Input does not identify the corrected checkpoint')

def group_stats(scores, groups):
    ids = np.unique(groups[groups >= 0])
    rows = []
    for g in ids:
        x = scores[groups == g].astype(float)
        if len(x) >= 2:
            rows.append((int(g), len(x), x.mean(), np.sum((x-x.mean())**2)))
    if not rows:
        raise ValueError('No eligible groups')
    return np.array(rows)

def panel_a(a):
    m = read(a.cache/'cache_manifest.json'); corrected(m)
    records = sorted(m['records'], key=lambda r:r['market'])
    rng = np.random.default_rng(a.seed)
    rows, audit = [], []
    for rec in records:
        path = (a.cache/rec['cache']).resolve()
        if not path.is_relative_to(a.cache.resolve()) or sha(path) != rec['cache_sha256']:
            raise ValueError('Invalid cache path/hash')
        with np.load(path, allow_pickle=False) as d:
            test = d['test_idx']; labels = d['labels'][test].reshape(-1)
            groups = d['group'][test]
            scores = [d[k][test].reshape(-1) for k in ['local','federated']]
        if any(not np.isfinite(x).all() for x in scores):
            raise ValueError('Nonfinite scores')
        stats = [group_stats(x,groups) for x in scores]
        np.testing.assert_array_equal(stats[0][:,:2],stats[1][:,:2])
        dof = stats[0][:,1]-1
        # Same market order and paired draws as the historical group bootstrap.
        ix = rng.integers(0,len(dof),(a.draws,len(dof)))
        den = dof[ix].sum(axis=1)
        boot = [np.sqrt(s[:,3][ix].sum(axis=1)/den) for s in stats]
        if np.any(boot[0] == 0):
            raise ValueError('Undefined bootstrap dispersion ratio')
        ratio = boot[1]/boot[0]
        for j,detector in enumerate(['local','federated']):
            s = stats[j]; x = scores[j]
            lo,hi = np.quantile(boot[j],[.025,.975])
            row = dict(Market=rec['market'],Detector=detector,
                illicit_edge_sd=float(np.std(x[labels==1],ddof=1)),
                mu_in=float(np.average(s[:,2],weights=s[:,1])),
                rho=float(np.sqrt(s[:,3].sum()/dof.sum())),rho_low=float(lo),rho_high=float(hi),
                AUPRC=float(average_precision_score(labels,x)),checkpoint_sha256=EXPECTED)
            if j:
                rlo,rhi=np.quantile(ratio,[.025,.975])
                row.update(rho_ratio=row['rho']/rows[-1]['rho'],ratio_low=float(rlo),ratio_high=float(rhi))
            rows.append(row)
            for g,n,mean,sse in s:
                audit.append(dict(Market=rec['market'],Detector=detector,Group=int(g),N_edges=int(n),Mean=mean,SSE=sse))
    a.output.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(a.output/'table21_panelA.csv',index=False)
    pd.DataFrame(audit).to_csv(a.output/'group_audit.csv',index=False)
    save(a.output/'metadata.json',dict(checkpoint_sha256=EXPECTED,source_manifest=m,
        draws=a.draws,seed=a.seed,script_sha256=sha(__file__),
        bootstrap='Paired n-out-of-n groups within market; 95% percentile intervals; fixed fitted detectors'))

def figure(a):
    meta=read(a.noise/'experiment_B_run_metadata.json'); corrected(meta)
    noise_meta=read(a.noise/'noise_metadata.json'); corrected(noise_meta)
    source=a.noise/'country_trials.csv'
    df=pd.read_csv(source)
    df=df[(df.Sigma==0)&(df.Lambda==.1)&(df.Repeat==0)].copy()
    script=Path(__file__).with_name('generate_figure3_B2.py')
    spec=importlib.util.spec_from_file_location('figure3_saved',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    df=module.validate(df)
    a.output.mkdir(parents=True,exist_ok=False)
    csv=a.output/'clean_B2.csv';df.to_csv(csv,index=False)
    save(a.output/'experiment_B_run_metadata.json',meta)
    module.main(argparse.Namespace(csv=csv,config=a.output/'experiment_B_run_metadata.json',output=a.output))
    plotted=pd.read_csv(a.output/'figure3_plot_data.csv')
    ratios=plotted.pivot(index='Market',columns='Variant',values='Malicious_ratio')
    totals=plotted[plotted.Market=='Overall'].set_index('Variant')
    panel=ratios.rename(index={'Overall':'Overall ratio'})
    for label,col in [('Accounts flagged','N_accounts_flagged'),('Malicious accounts','N_malicious'),('Empty clusters','N_empty_clusters')]:
        panel.loc[label]=totals[col]
    panel.to_csv(a.output/'table21_panelB.csv')
    save(a.output/'checkpoint_provenance.json',dict(checkpoint_sha256=EXPECTED,
        source=str(source.resolve()),source_sha256=sha(source),script_sha256=sha(__file__)))

def regression(a):
    new_meta=read(a.new/'metadata.json')
    cache=Path(new_meta['arguments']['cache'])
    corrected(read(cache/'cache_manifest.json'))
    for root in [a.old,a.new]:
        meta=read(root/'metadata.json')
        if meta.get('status')!='complete' or meta.get('smoke_test'):
            raise ValueError('Require complete non-smoke runs')
    checked=[]
    for filename in ['seed_subsets.csv','trials.csv','summary.csv','paired_differences.csv']:
        frames=[]
        for root in [a.old,a.new]:
            d=pd.read_csv(root/filename)
            d=d[d.experiment.isin(['known','pooling'])]
            if 'method' in d:
                d=d[(d.method=='ppr')&(d['lambda']==0)]
            if 'left' in d:
                def pure(v):
                    x=json.loads(v);return x[1]==0 and x[2]=='ppr'
                d=d[d.left.map(pure)&d.right.map(pure)]
            if d.empty: raise ValueError('Empty comparison: '+filename)
            keys=[k for k in ['market','experiment','group','k','subset','condition','metric','left','right'] if k in d]
            if d.duplicated(keys).any(): raise ValueError('Duplicate comparison keys')
            frames.append(d.sort_values(keys).reset_index(drop=True))
        pd.testing.assert_frame_equal(*frames,check_exact=True,check_dtype=False)
        checked.append(dict(file=filename,rows=len(frames[0]),old_sha256=sha(a.old/filename),new_sha256=sha(a.new/filename)))
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/'lambda_zero_checks.json',dict(status='passed',checkpoint_sha256=EXPECTED,
        checks=checked,script_sha256=sha(__file__)))
    print('PASS: exact lambda=0 PPR results, seeds, intervals and paired pooling comparisons')

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    q=sub.add_parser('panel-a');q.add_argument('--cache',type=Path,required=True)
    q.add_argument('--draws',type=int,default=20000);q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('figure3');q.add_argument('--noise',type=Path,required=True)
    q=sub.add_parser('lambda-zero');q.add_argument('--old',type=Path,required=True);q.add_argument('--new',type=Path,required=True)
    for q in sub.choices.values():q.add_argument('--output',type=Path,required=True)
    return p

if __name__=='__main__':
    args=parser().parse_args()
    if args.output.exists():raise ValueError('Choose a new output directory')
    if args.task=='panel-a' and (args.draws<100 or args.seed<0):raise ValueError('Invalid bootstrap settings')
    {'panel-a':panel_a,'figure3':figure,'lambda-zero':regression}[args.task](args)
