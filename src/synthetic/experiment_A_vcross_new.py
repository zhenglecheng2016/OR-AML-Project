"""Figure 8: directed planted-group experiments with seed-set PPR.
Defaults match the requested n=10000, s=100, pin=.1, pout=.01, a=.15,
m0=.05, beta=.4 and 30 independent graphs per cell. No input files needed.
Exact Bernoulli directed edges and clipped Gaussian score noise implement the paper.
The reference prototype uses approximate edge sampling and uniform noise instead.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import ndtr
from scipy.stats import t as student_t


def graph_edges(n, s, pin, pout, rng):
    """Independent directed Bernoulli edges; no self-loops, no duplicates."""
    rows, cols = [], []
    for start in range(0, n, 128):
        ids = np.arange(start, min(start+128, n))
        block = rng.random((len(ids), n))
        keep = block < pout
        inside = ids < s
        keep[inside, :s] = block[inside, :s] < pin
        keep[np.arange(len(ids)), ids] = False
        r,c = np.nonzero(keep)
        rows.append(ids[r]); cols.append(c)
    return np.concatenate(rows), np.concatenate(cols)


def clipped_mean(mu, sigma):
    if sigma == 0:
        return float(np.clip(mu, 0, 1))
    l, u = -mu/sigma, (1-mu)/sigma
    phi = lambda x: np.exp(-x*x/2)/np.sqrt(2*np.pi)
    return float(mu*(ndtr(u)-ndtr(l)) + sigma*(phi(l)-phi(u)) + ndtr(-u))


def mean_field(n,s,pin,pout,lam,mean_bg,mean_in,a,v):
    """Exact Lemma 1 identities, generalized to arbitrary restart vector v."""
    h = pin*(1-lam+lam*mean_in); g = pout*(1-lam+lam*mean_bg)
    di = (s-1)*h+(n-s)*g; do = (n-1)*g
    if min(di,do,g)<=0:
        raise ValueError('Mean-field degree must be positive')
    t=1-a; x=(s-1)*h/di; b=s/(n-1)
    R=(a*v[:s].sum()+t*b)/(1-t*(x-b))
    H,J,B=h/di,g/di,g/do
    mui=t*(H*R+B*(1-R))/(1+t*H)
    muo=t*(J*R+B*(1-R))/(1+t*B)
    rbar=np.full(n,muo); rbar[:s]=mui
    rbar[:s]+=a*v[:s]/(1+t*H)
    rbar[s:]+=a*v[s:]/(1+t*B)
    return rbar,mui,muo


def ppr(W,v,a,tol=1e-11,max_iter=500):
    d=np.asarray(W.sum(axis=1)).ravel()
    inv=np.divide(1.,d,out=np.zeros_like(d),where=d>0)
    WT=W.T.tocsr(); r=v.copy()
    for iteration in range(max_iter):
        new=a*v+(1-a)*(WT@(inv*r)+r[d==0].sum()*v)
        error=np.abs(new-r).sum(); r=new
        if error<tol:
            return r,d,iteration+1,error,int((d==0).sum())
    raise RuntimeError(f'PPR failed to converge: L1 residual={error}')


def uniform(n, ids):
    v=np.zeros(n); v[ids]=1/len(ids); return v


def evaluate(r,d,v,s,rbar,mui,muo,common_exclude):
    ids=np.arange(len(r)); eligible=v==0
    inner=eligible & (ids<s); outer=eligible & (ids>=s)
    result={}
    for prefix,mask in [('oracle',eligible),('common',~common_exclude)]:
        L=int(np.sum(mask & (ids<s)))
        if L<=0: raise ValueError('No unseeded group members remain')
        candidates=ids[mask]
        for name,score in [('raw',r),('degree',np.divide(r,d,out=np.zeros_like(r),where=d>0))]:
            order=np.lexsort((candidates,-score[candidates]))
            recovered=int(np.sum(candidates[order[:L]]<s))
            result[f'{prefix}_{name}']=recovered/L
            result[f'{prefix}_{name}_recovered']=recovered
        result[prefix+'_budget']=L
    result.update(realized_ratio=float(r[inner].mean()/r[outer].mean()),
                  mean_field_ratio=mui/muo,
                  max_relative_deviation=float(np.max(np.abs(r[eligible]-rbar[eligible])/rbar[eligible])),
                  seed_count=int((v>0).sum()),true_seed_count=int((v[:s]>0).sum()),
                  in_group_restart_mass=float(v[:s].sum()),mass=float(r.sum()))
    return result


def score_stats(y,inside):
    if not inside.any() or inside.all(): raise ValueError('Both edge classes required')
    mi=float(y[inside].mean()); mo=float(y[~inside].mean())
    si=float(y[inside].std()); so=float(y[~inside].std())
    return dict(m0_hat=mo,beta_hat=mi-mo,rho_hat=max(si,so),
                sd_in=si,sd_background=so,n_edges_in=int(inside.sum()),n_edges_background=int((~inside).sum()))


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(args):
    if not 0<args.s<args.n or args.reps<2: raise ValueError('Require 0<s<n and reps>=2')
    if not 0<args.a<1 or not 0<args.pout<1 or not 0<args.pin<1: raise ValueError('Invalid probabilities')
    if any(k<=0 or k>=args.s for k in args.ks): raise ValueError('Seed counts must be in (0,s)')
    if args.k<=1 or args.k+args.shared_k>=args.s: raise ValueError('Need 1<k and k+shared_k<s')
    if args.shared_k<=0 or not 0<args.eta<1 or not 0<args.q_local<1: raise ValueError('Invalid seed mixture')
    if any(x<0 or not np.isfinite(x) for x in args.sigmas): raise ValueError('Invalid sigma')
    if any(not 0<x<1 for x in args.pins): raise ValueError('Invalid separation grid')
    if args.seed<0 or not 0<=args.separation_lambda<=1 or not np.isfinite([args.m0,args.beta]).all():
        raise ValueError('Invalid seed, separation lambda, or score parameters')
    ntrue=int(round(args.k*args.q_local))
    if ntrue<=0 or ntrue>=args.k or args.k-ntrue>args.n-args.s: raise ValueError('Invalid contaminated seed support')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'run_arguments.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2),encoding='utf-8')
    rows=[]
    # Exact class means under clipped Gaussian noise, not plug-in estimates.
    def cell(panel,x,pin,rep):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,ord(panel),rep,int(round(x*1000000)) if panel=='c' else 0]))
        rr,cc=graph_edges(args.n,args.s,pin,args.pout,rng)
        inside=(rr<args.s)&(cc<args.s)
        z=rng.standard_normal(len(rr))
        true_order=rng.permutation(args.s); false_order=args.s+rng.permutation(args.n-args.s)
        return rr,cc,inside,z,true_order,false_order
    def one(panel,x,pin,rep,lam,sigma,v,common,method,qL,qC,eta,kL,kC,data):
        rr,cc,inside,z,_,_=data
        y=np.clip(args.m0+args.beta*inside+sigma*z,0,1)
        W=sp.csr_matrix(((1-lam)+lam*y,(rr,cc)),shape=(args.n,args.n))
        r,d,it,err,dang=ppr(W,v,args.a)
        mo=clipped_mean(args.m0,sigma);mi=clipped_mean(args.m0+args.beta,sigma)
        rb,mui,muo=mean_field(args.n,args.s,pin,args.pout,lam,mo,mi,args.a,v)
        stats=evaluate(r,d,v,args.s,rb,mui,muo,common)
        rows.append(dict(panel=panel,x=x,pin=pin,separation=args.s*(pin-args.pout),repeat=rep,
                         method=method,lam=lam,sigma=sigma,k_local=kL,k_shared=kC,q_local=qL,q_shared=qC,eta=eta,
                         m0_expected=mo,beta_expected=mi-mo,iterations=it,l1_step=err,dangling_nodes=dang,
                         **score_stats(y,inside),**stats))
    for panel in args.panels:
        grid={'a':args.ks,'b':args.sigmas,'c':args.pins}[panel]
        for x in grid:
            pin=x if panel=='c' else args.pin
            for rep in range(args.reps):
                data=cell(panel,x,pin,rep);tr,fa=data[-2:]
                if panel=='a':
                    v=uniform(args.n,tr[:int(x)])
                    for lam in [0.,.5,1.]:
                        one(panel,x,pin,rep,lam,0.,v,v>0,f'lambda={lam:g}',1.,1.,0.,int(x),0,data)
                elif panel=='b':
                    v=uniform(args.n,tr[:args.k])
                    for lam in [0.,.5,1.]:
                        one(panel,x,pin,rep,lam,float(x),v,v>0,f'lambda={lam:g}',1.,1.,0.,args.k,0,data)
                else:
                    # Purity: identical support size k, shared seeds are a subset of
                    # true local seeds, so no change in support or oracle budget.
                    local_ids=np.r_[tr[:ntrue],fa[:args.k-ntrue]]
                    vl=uniform(args.n,local_ids); vc=uniform(args.n,tr[:ntrue])
                    mixed=(1-args.eta)*vl+args.eta*vc
                    for method,v,eta in [('purity_local',vl,0.),('purity_shared',mixed,args.eta)]:
                        one(panel,x,pin,rep,0.,0.,v,vl>0,method,ntrue/args.k,1.,eta,args.k,ntrue,data)
                    one(panel,x,pin,rep,args.separation_lambda,0.,mixed,vl>0,'purity_full',ntrue/args.k,1.,args.eta,args.k,ntrue,data)
                    # Dispersion: equal pure mass on disjoint supports when eta=.5
                    # and shared_k=k; common evaluation excludes both supports.
                    vl=uniform(args.n,tr[:args.k]);vc=uniform(args.n,tr[args.k:args.k+args.shared_k])
                    mixed=(1-args.eta)*vl+args.eta*vc; common=mixed>0
                    for method,v,eta in [('dispersion_local',vl,0.),('dispersion_shared',mixed,args.eta)]:
                        one(panel,x,pin,rep,0.,0.,v,common,method,1.,1.,eta,args.k,args.shared_k,data)
                    one(panel,x,pin,rep,args.separation_lambda,0.,mixed,common,'dispersion_full',1.,1.,args.eta,args.k,args.shared_k,data)
                write_csv(out/'trials.csv',rows)
                print(f'Panel {panel}: x={x:g}, graph {rep+1}/{args.reps}',flush=True)
    summarize_and_plot(out,rows,args)
    metadata=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        graph='Exact directed independent Bernoulli, zero diagonal; no symmetrization',
        noise='Gaussian per directed edge, clipped to [0,1]; empirical rho=max within-class SD',
        mean_field='Lemma 1 exact expected graph; analytical post-clipping means; generalized seed mass',
        degree_ranking='r/d with weighted OUT-degree, zero degree assigned rank score zero',
        uncertainty='Student-t pointwise 95% CI across independent graph draws, paired methods within cell',
        purity='same seed support; shared mass on true subset of local support; q_L from realized count',
        dispersion='disjoint added true seeds; primary comparison excludes union for BOTH operators',
        oracle='own non-seed precision at L=s-number of own true seeds also saved for every operator',
        limitations='No theorem pass/fail; graph and noise variability combined. Fixed k, q and eta defaults are choices.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (out/'caption.txt').write_text(
        f'(a) k={args.ks}, lambda=0,0.5,1; sigma=0. (b) k={args.k}; sigma={args.sigmas}. '
        f'(c) local/shared curves lambda=0, full curves lambda={args.separation_lambda:g}, sigma=0; purity: k={args.k} for both, q_L={ntrue/args.k:g}, q_C=1, eta={args.eta:g}; '
        f'dispersion: k_L={args.k}, k_C={args.shared_k} disjoint, q_L=q_C=1, eta={args.eta:g}. '
        'Panels c use common candidates and common oracle budgets within each comparison. '
        'Bands: pointwise 95% Student-t intervals over independent graphs. Raw r and weighted-outdegree r/d rankings. '
        'No supplied seeds count as recovered.',encoding='utf-8')


def summarize_and_plot(out,rows,args):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.DataFrame(rows)
    keys=['panel','x','method','lam','sigma','pin','k_local','k_shared','q_local','q_shared','eta']
    metrics=['oracle_raw','oracle_degree','common_raw','common_degree','realized_ratio','mean_field_ratio',
             'max_relative_deviation','m0_hat','beta_hat','rho_hat','sd_in','sd_background','seed_count','in_group_restart_mass']
    records=[]
    for key,group in df.groupby(keys,sort=False):
        record=dict(zip(keys,key));record['n_graphs']=len(group)
        for col in metrics:
            vals=group[col].to_numpy();mean=vals.mean();sd=vals.std(ddof=1)
            half=student_t.ppf(.975,len(vals)-1)*sd/np.sqrt(len(vals))
            record.update({col+'_mean':mean,col+'_sd':sd,col+'_lo':mean-half,col+'_hi':mean+half})
        records.append(record)
    summary=pd.DataFrame(records);summary.to_csv(out/'cell_summary.csv',index=False)
    # Sigma diagnostics are identical across lambdas; remove duplicated entries.
    df[df.panel.eq('b')].drop_duplicates(['x','repeat']).to_csv(out/'panel_b_score_diagnostics.csv',index=False)
    for rank in ['raw','degree']:
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,panel,kind,title in [(axes[0,0],'a',None,'(a) Seed count'),(axes[0,1],'b',None,'(b) Score noise'),
                                  (axes[1,0],'c','purity','(c-i) Seed purity'),(axes[1,1],'c','dispersion','(c-ii) Seed dispersion')]:
            sub=summary[summary.panel.eq(panel)]
            if kind: sub=sub[sub.method.str.startswith(kind)]
            metric=('common_' if panel=='c' else 'oracle_')+rank
            for method,g in sub.groupby('method',sort=False):
                g=g.sort_values('x');x=args.s*(g.x.to_numpy()-args.pout) if panel=='c' else g.x.to_numpy()
                ax.plot(x,g[metric+'_mean'],marker='o',label=method.replace('_',' '))
                ax.fill_between(x,np.maximum(0,g[metric+'_lo']),np.minimum(1,g[metric+'_hi']),alpha=.16)
            ax.set(title=title,ylabel='Precision at oracle budget (= unseeded recall)',
                   xlabel={'a':'Number of true seeds k','b':'Gaussian noise SD before clipping','c':r'Group separation $s(p_{in}-p_{out})$'}[panel],ylim=(0,1.02))
            if len(sub): ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        fig.suptitle('Ranking by raw r' if rank=='raw' else 'Ranking by r / weighted out-degree')
        fig.tight_layout();fig.savefig(out/f'Figure8_{rank}.png',dpi=250);fig.savefig(out/f'Figure8_{rank}.svg');plt.close(fig)


def self_test():
    rng=np.random.default_rng(9);n,s=45,12
    rr,cc=graph_edges(n,s,.5,.15,rng)
    assert not np.any(rr==cc) and len(set(zip(rr,cc)))==len(rr)
    assert set(zip(rr,cc))!=set(zip(cc,rr))
    v=np.zeros(n);v[[0,1,20]]=[.2,.3,.5]
    # Closed form against direct linear solve on the exact expected graph.
    for lam in [0,.5,1]:
        h=.5*(1-lam+lam*.45);g=.15*(1-lam+lam*.05)
        W=np.full((n,n),g);W[:s,:s]=h;np.fill_diagonal(W,0)
        d=W.sum(1);P=W/d[:,None]
        exact=np.linalg.solve(np.eye(n)-.85*P.T,.15*v)
        rb,mi,mo=mean_field(n,s,.5,.15,lam,.05,.45,.15,v)
        assert np.allclose(exact,rb,atol=1e-12)
        actual,degree,_,_,_=ppr(sp.csr_matrix(W),v,.15)
        assert np.allclose(actual,rb,atol=1e-10)
        metrics=evaluate(actual,degree,v,s,rb,mi,mo,v>0)
        assert metrics['oracle_budget']==s-2
    # Dangling correction conserves mass even for an empty graph.
    r,_,_,_,_=ppr(sp.csr_matrix((n,n)),v,.15);assert np.allclose(r,v)
    assert clipped_mean(.4,0)==.4 and abs(clipped_mean(.5,.8)-.5)<1e-12
    print('PASS: directed graph, no loops/duplicates, exact mean-field identities, PPR orientation, oracle exclusion, dangling mass, clipped means')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'figure8_seedset_results')
    p.add_argument('--n',type=int,default=10000);p.add_argument('--s',type=int,default=100)
    p.add_argument('--pin',type=float,default=.1);p.add_argument('--pout',type=float,default=.01)
    p.add_argument('--a',type=float,default=.15);p.add_argument('--m0',type=float,default=.05)
    p.add_argument('--beta',type=float,default=.4);p.add_argument('--reps',type=int,default=30)
    p.add_argument('--ks',type=int,nargs='+',default=[1,5,10,25,50])
    p.add_argument('--k',type=int,default=10);p.add_argument('--shared-k',type=int,default=10)
    p.add_argument('--separation-lambda',type=float,default=.5)
    p.add_argument('--q-local',type=float,default=.6);p.add_argument('--eta',type=float,default=.5)
    p.add_argument('--sigmas',type=float,nargs='+',default=[0,.1,.2,.4,.8,1.2,1.6,2.])
    p.add_argument('--pins',type=float,nargs='+',default=[.015,.025,.04,.06,.08,.1,.125,.15])
    p.add_argument('--panels',nargs='+',choices=['a','b','c'],default=['a','b','c'])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:run(args)
