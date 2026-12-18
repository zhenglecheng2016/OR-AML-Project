"""Task 5: Panel A background/contrast and Figure 4 post-clipping quantities.
Matches earlier noise script: same standard-normal draw keyed by market, trial;
training edges keep known labels; noise only on other edges.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from common import fresh,save_json,model_quantities,load_verified_manifest

def main(a):
 if a.repeats<2 or a.seed<0:raise ValueError('Use >=2 repeats and a nonnegative seed')
 manifest=load_verified_manifest(a.cache);out=fresh(a.output);panel=[];trials=[]
 for gi,rec in enumerate(manifest['records']):
  with np.load(a.cache/rec['cache'],allow_pickle=False) as d:
   test=d['test_idx'];group=d['group'];bg=d['background'];train=d['train_idx']
   for detector in ['federated','local']:
    if detector not in d:continue
    row=model_quantities(d[detector][test],group[test],bg[test])
    panel.append(dict(Market=rec['market'],Detector=detector,uncertainty='single fitted-model point estimate; no CI computed',**row))
   base=d['federated'].copy();base[train]=d['labels'][train]
   eligible=np.ones(len(base),bool);eligible[train]=False
   for rep in range(a.repeats):
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,gi,rep]));z=rng.standard_normal(len(base))
    for sigma in [0.,.8]:
     values=base.copy();values[eligible]=np.clip(base[eligible]+sigma*z[eligible],0,1)
     for scope,idx in [('operator_all_edges',np.arange(len(base))),('test_edges',test)]:
      row=model_quantities(values[idx],group[idx],bg[idx])
      trials.append(dict(Market=rec['market'],scope=scope,Sigma=sigma,Repeat=rep,**row))
 pd.DataFrame(panel).to_csv(out/'panelA_score_quantities.csv',index=False)
 df=pd.DataFrame(trials);df.to_csv(out/'figure4_score_trials.csv',index=False)
 metrics=['m0_hat','mu_in_all','beta_all','rho_class_max','sd_in','sd_background','rho_group_pooled']
 summary=df.groupby(['Market','scope','Sigma'])[metrics].agg(['mean','std','count']);summary.columns=['_'.join(x) for x in summary.columns]
 summary=summary.reset_index();summary['uncertainty']=np.where(summary.Sigma==0,'deterministic repeated baseline; no independent-run uncertainty','mean and sample SD over noise draws; not CI')
 summary.to_csv(out/'figure4_score_summary.csv',index=False)
 save_json(out/'metadata.json',dict(source_manifest=manifest,repeats=a.repeats,seed=a.seed,
  mu_in='Panel A: only groups with >=2 test edges, matching previous weighted group mean',
  beta='mu_in minus background mean; not the old column previously called beta',
  rho='rho_class_max is maximum of two across-edge class SDs; rho_group_pooled retains old estimator. Neither is repeated-run max entrywise variance',
  limitations='Background absence is annotation-based, not proof of benignness. Excluded disjoint/ambiguous memberships reported. Old local checkpoint results cannot be inferred from aggregate CSVs.'))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--repeats',type=int,default=10);p.add_argument('--seed',type=int,default=42)
 a=p.parse_args()
 if a.repeats<2:raise ValueError('At least two repeats required for SD')
 main(a)
