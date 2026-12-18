"""Task 9: regenerate noise figures from trials, and header-free sensitivity Figure 7.
The supplied AML_Project.pdf page 45 has an unlettered 3x2 Figure 7.
Figure7a denotes its upper-left panel ONLY; full figure is also exported.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import fresh,save_json,sha

METHODS=['vanilla','weighted','vcross','crossbank_ppr']
LABELS=['Vanilla PPR','Weighted PPR','Seeds-only PPR','Cross-bank PPR']
def save(fig,out,name):
 fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=250);fig.savefig(out/(name+'.pdf'));plt.close(fig)

def validate_noise_trials(df):
 """Accept producer's legacy zero/undefined ratio convention, never treat 0/0 as precision zero."""
 df=df.copy()
 if not (df.Market=='Overall').all():raise ValueError('Expected already summed overall trial counts')
 if df.duplicated(['Lambda','Sigma','Repeat','Variant']).any():raise ValueError('Duplicate trial keys')
 if not set(df.Variant).issubset(METHODS):raise ValueError('Unknown variant')
 for col in ['N_accounts_flagged','N_malicious','N_empty_clusters']:
  v=df[col].to_numpy(float)
  if not np.isfinite(v).all() or (v<0).any() or (v!=np.floor(v)).any():raise ValueError('Counts must be finite nonnegative integers')
 if (df.N_malicious>df.N_accounts_flagged).any():raise ValueError('More malicious than flagged accounts')
 defined=df.N_accounts_flagged>0
 expected=df.loc[defined,'N_malicious']/df.loc[defined,'N_accounts_flagged']
 if not np.allclose(expected,df.loc[defined,'Malicious_ratio']):raise ValueError('Overall ratio is not ratio of summed counts')
 empty=df.loc[~defined,'Malicious_ratio']
 if not (empty.isna()|empty.eq(0)).all():raise ValueError('Invalid zero-denominator ratio')
 df.loc[~defined,'Malicious_ratio']=np.nan;df['Ratio_defined']=defined
 return df

def noise(source,out):
 file=source/'overall_trials.csv';df=validate_noise_trials(pd.read_csv(file))
 metrics=['Malicious_ratio','N_malicious','N_accounts_flagged','N_empty_clusters']
 summary=df.groupby(['Lambda','Sigma','Variant'])[metrics].agg(['mean','std','count']).reset_index()
 summary.columns=['_'.join(filter(None,c)) for c in summary.columns]
 coverage=df.groupby(['Lambda','Sigma','Variant']).agg(N_trials=('Repeat','size'),N_defined_ratios=('Ratio_defined','sum')).reset_index()
 summary=summary.merge(coverage,on=['Lambda','Sigma','Variant'],validate='one_to_one')
 summary['N_undefined_ratios']=summary.N_trials-summary.N_defined_ratios
 # Do not show a selective conditional average as an unconditional trial mean.
 summary.loc[summary.N_undefined_ratios>0,['Malicious_ratio_mean','Malicious_ratio_std']]=np.nan
 summary.to_csv(out/'noise_plot_summary.csv',index=False)
 for sigma in [0.,.8]:
  sub=df[np.isclose(df.Sigma,sigma)]
  if sub.empty:raise ValueError(f'Missing sigma={sigma}')
  if sigma==0 and (sub.groupby(['Lambda','Variant'])[metrics].nunique(dropna=False)>1).any().any():raise ValueError('Sigma-zero trials differ: cannot label deterministic')
  keys=sub[['Lambda','Repeat']].drop_duplicates()
  for method in METHODS:
   if len(sub[sub.Variant==method])!=len(keys):raise ValueError('Unbalanced method/run grid')
  fig,axes=plt.subplots(2,2,figsize=(11,7))
  for ax,metric,ylabel in zip(axes.flat,metrics,['Overall malicious-account ratio','Malicious accounts','Flagged accounts','Clusters without malicious accounts']):
   for method,label in zip(METHODS,LABELS):
    s=summary[np.isclose(summary.Sigma,sigma)&(summary.Variant==method)].set_index('Lambda').sort_index()
    if s.empty or (s.N_trials<2).any():raise ValueError('Missing method or insufficient repeats for SD')
    s=s.rename(columns={metric+'_mean':'mean',metric+'_std':'std'})
    x=s.index.to_numpy(float);mean=s['mean'].to_numpy();sd=s['std'].to_numpy()
    ax.plot(x,mean,'o-',label=label)
    if sigma!=0:ax.fill_between(x,mean-sd,mean+sd,alpha=.14)
   ax.set(xlabel=r'Prediction mixing weight $\lambda$',ylabel=ylabel);ax.grid(alpha=.2)
  axes[0,0].legend(fontsize=8)
  suffix='; undefined ratio cells omitted' if not sub.Ratio_defined.all() else ''
  fig.suptitle('Fixed seeds; '+rf'$\sigma={sigma:g}$; '+('deterministic baseline' if sigma==0 else r'mean $\pm$ 1 SD over noise draws (not CI)')+suffix)
  save(fig,out,f'Figure3_lambda_sigma_{sigma:g}')
 return dict(source=str(file),sha256=sha(file),aggregation='overall ratio from summed market counts',uncertainty='sample SD across noise draws at sigma=.8; sigma=0 deterministic',
             zero_flagged_policy='0/0 is undefined. Legacy 0 or NaN input accepted. If any draw has undefined ratio, omit ratio mean/SD for that cell; retain count plots and report defined/undefined counts.')

def sensitivity(source,out):
 files=['sensitivity_S1_alpha.csv','sensitivity_S2a_threshold.csv','sensitivity_S2b_contamination.csv']
 xlabels=[r'Restart probability $\alpha_{PPR}$','Seed threshold','Seed contamination']
 fig,axes=plt.subplots(3,2,figsize=(11,10));records=[];first=None
 for row,(file,xlabel) in enumerate(zip(files,xlabels)):
  df=pd.read_csv(source/file);df=df[df.Market!='Overall']
  if df.duplicated(['Label','Market','Variant']).any():raise ValueError('Repeated market cells: choose run aggregation explicitly')
  # Preserve the draft's caption: counts summed; ratio is the unweighted market mean.
  s=df.groupby(['Label','Variant'],sort=False).agg(N_malicious=('N_malicious','sum'),Mal_ratio=('Mal_ratio','mean')).reset_index()
  if row==0:first=s
  labels=s.Label.drop_duplicates().tolist();x=np.arange(len(labels));w=.19
  for col,metric in enumerate(['N_malicious','Mal_ratio']):
   ax=axes[row,col]
   for j,(method,name) in enumerate(zip(METHODS,LABELS)):
    vals=s[s.Variant==method].set_index('Label').reindex(labels)[metric]
    if vals.isna().any():raise ValueError('Missing sensitivity cell')
    ax.bar(x+(j-1.5)*w,vals,width=w,label=name)
   ax.set_xticks(x,labels);ax.set(xlabel=xlabel,ylabel='Malicious accounts' if col==0 else 'Mean market malicious-account ratio');ax.grid(axis='y',alpha=.2)
  records.append(dict(file=str(source/file),sha256=sha(source/file)))
 axes[0,0].legend(fontsize=8,loc='upper left');save(fig,out,'Figure7_sensitivity_no_header')
 fig,ax=plt.subplots(figsize=(6,4));labels=first.Label.drop_duplicates().tolist();x=np.arange(len(labels))
 for j,(method,name) in enumerate(zip(METHODS,LABELS)):
  ax.bar(x+(j-1.5)*.19,first[first.Variant==method].set_index('Label').reindex(labels).N_malicious,width=.19,label=name)
 ax.set_xticks(x,labels);ax.set(xlabel=xlabels[0],ylabel='Malicious accounts');ax.legend(fontsize=8);save(fig,out,'Figure7a_no_header')
 return dict(sources=records,figure_identity='Draft page45 Figure7, unlettered 3x2 sensitivity figure; a interpreted as upper-left panel',
  uncertainty='single-run numbers; no error bars computed',aggregation='counts summed; right panels mean market ratio, preserving current caption (not overall pooled ratio)')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--noise-dir',type=Path);p.add_argument('--sensitivity-dir',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not a.noise_dir and not a.sensitivity_dir:p.error('Supply at least one input directory')
 out=fresh(a.output);meta={}
 if a.noise_dir:meta['noise']=noise(a.noise_dir,out)
 if a.sensitivity_dir:meta['sensitivity']=sensitivity(a.sensitivity_dir,out)
 save_json(out/'figure_provenance.json',meta)
