import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument('--input',type=Path,default=Path('reruns_corrected/table21_sensitivity'))
root=parser.parse_args().input
d=pd.read_csv(root/'overall_trials.csv')
methods=['vanilla','weighted','seeds_only','full']
names={'vanilla':'Vanilla PPR','weighted':'Weighted PPR','seeds_only':'Shared seeds','full':'Cross-bank PPR'}
colors={'vanilla':'#4477AA','weighted':'#EE6677','seeds_only':'#228833','full':'#AA3377'}
metrics=[('flagged','Flagged accounts'),('malicious','Malicious accounts'),('N_empty_clusters','Empty clusters'),('ratio','Malicious-account ratio')]
def panel(ax,frame,xlabel,metric,title=None,uncertainty=False):
    field,ylabel=metric;values=sorted(frame.Value.unique());x=np.arange(len(values));width=.19
    for j,m in enumerate(methods):
        sub=frame[frame.Variant.eq(m)]
        grp=sub.groupby('Value')[field].agg(['mean','std']).reindex(values)
        y=grp['mean'].to_numpy()
        ax.bar(x+(j-1.5)*width,y,width,label=names[m],color=colors[m])
        if uncertainty and sub.Draw.nunique()>1:
            ax.errorbar(x+(j-1.5)*width,y,yerr=grp['std'].fillna(0).to_numpy(),fmt='none',color='black',capsize=2,linewidth=.8)
    ax.set_xticks(x,[f'{v:g}' for v in values]);ax.set_xlabel(xlabel);ax.set_ylabel(ylabel)
    if title:ax.set_title(title)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
for sweep,xlabel,number in [('alpha',r'Restart probability $\alpha_{PPR}$',5),('tau',r'Seed threshold $\tau_{seed}$',6)]:
    fig,axes=plt.subplots(1,4,figsize=(17,4.5))
    for ax,metric in zip(axes,metrics):panel(ax,d[d.Sweep.eq(sweep)],xlabel,metric)
    axes[0].legend(fontsize=8);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(root/f'Figure{number}_table21_sensitivity.{ext}',dpi=230,bbox_inches='tight')
    plt.close(fig)
fig,axes=plt.subplots(3,2,figsize=(12,12))
for i,(sweep,xlabel) in enumerate([('alpha',r'Restart probability $\alpha_{PPR}$'),('tau',r'Seed threshold $\tau_{seed}$'),('contamination','Seed contamination (%)')]):
    frame=d[d.Sweep.eq(sweep)].copy()
    if sweep=='contamination':frame['Value']=frame.Value*100
    panel(axes[i,0],frame,xlabel,metrics[1],uncertainty=sweep=='contamination')
    panel(axes[i,1],frame,xlabel,metrics[3],uncertainty=sweep=='contamination')
axes[0,0].legend(fontsize=8);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(root/f'Figure7_table21_sensitivity.{ext}',dpi=230,bbox_inches='tight')
plt.close(fig)
print('Saved Figures 5–7 to',root.resolve())
