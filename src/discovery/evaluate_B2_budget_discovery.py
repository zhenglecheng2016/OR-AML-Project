"""Budget-matched B2 evaluation. Existing experiments remain unchanged.
One PPR per seed; budget ranking = max normalized score across seed runs.
Bootstrap resamples account rows within each market, pairs methods, and reranks
using the resampled multiplicities. It is conditional on the fitted models and
scores, not a graph/group-cluster or retraining bootstrap.
"""
import argparse, importlib.util, itertools, json, os, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
METHODS=['vanilla','weighted','seeds_only','full','no_diffusion']


def metrics(selected,y,seeds,known):
    hit=selected & y; newly=hit & ~seeds; denom=int((y & ~seeds).sum())
    novel=hit & ~known; novel_denom=int((y & ~known).sum())
    return dict(flagged=int(selected.sum()),malicious=int(hit.sum()),
        ratio=float(hit.sum()/selected.sum()) if selected.any() else np.nan,
        supplied_seed_malicious=int((hit & seeds).sum()),newly_recovered=int(newly.sum()),
        nonseed_malicious_total=denom,nonseed_recall=float(newly.sum()/denom) if denom else np.nan,
        unknown_recovered=int(novel.sum()),unknown_malicious_total=novel_denom,
        unknown_recall=float(novel.sum()/novel_denom) if novel_denom else np.nan)


def diffuse(b,edge_idx,weights,seeds,n,a):
    import torch
    src=edge_idx[0];degree=torch.zeros(n,device=b.DEVICE).scatter_add_(0,src,weights)
    P=torch.sparse_coo_tensor(edge_idx,weights/degree[src].clamp_min(1e-12),(n,n)).coalesce()
    PT=P.transpose(0,1).coalesce();dangling=degree==0
    best=np.zeros(n);clusters=set();nonconverged=0
    for seed in np.flatnonzero(seeds):
        v=torch.zeros(n,device=b.DEVICE);v[int(seed)]=1
        r=torch.full((n,),1/n,device=b.DEVICE)
        for _ in range(300):
            new=(1-a)*(torch.sparse.mm(PT,r[:,None]).ravel()+r[dangling].sum()*v)+a*v
            error=torch.abs(new-r).sum().item();r=new
            if error<1e-5:break
        else:nonconverged+=1
        scores=(r/r.sum()).cpu().numpy();best=np.maximum(best,scores)
        cluster=tuple(np.flatnonzero(scores>.05))
        if len(cluster)>=2:clusters.add(cluster)
    retained=[]
    for c in sorted(clusters,key=lambda c:(-len(c),c)):
        if not any(set(c).issubset(old) for old in retained):retained.append(c)
    selected=np.zeros(n,dtype=bool)
    for c in retained:selected[list(c)]=True
    return best,selected,retained,nonconverged


def bootstrap(scores,y,eligible,budgets,B,rng):
    """Paired ordinary account bootstrap with budget selection rerun per draw.
    Zero scores are not evidence of discovery: only positive scores are eligible
    for selection. Hence fewer than k flagged accounts is explicitly possible.
    """
    ids=np.flatnonzero(eligible);N=len(ids)
    counts=np.zeros((B,len(METHODS),len(budgets),3)) # flagged, TP, eligible positives
    if not N:return counts
    orders={m:np.lexsort((ids,-scores[m][ids])) for m in METHODS}
    for rep in range(B):
        w=np.bincount(rng.integers(N,size=N),minlength=N)
        denominator=float(w@y[ids])
        for mi,m in enumerate(METHODS):
            order=orders[m];order=order[scores[m][ids[order]]>0]
            ww=w[order];cum=np.cumsum(ww);positive=y[ids[order]]
            for ki,k in enumerate(budgets):
                # Copies of one resampled account may occupy several ranking slots.
                chosen=np.minimum(ww,np.maximum(0,k-(cum-ww)))
                counts[rep,mi,ki]=[chosen.sum(),chosen@positive,denominator]
    return counts


def ci_rows(counts,market,budgets):
    records=[]
    for ki,k in enumerate(budgets):
        flagged=counts[:,:,ki,0];tp=counts[:,:,ki,1];total=counts[:,:,ki,2]
        for metric,denominator in [('precision',flagged),('recall',total)]:
            values=np.divide(tp,denominator,out=np.full_like(tp,np.nan),where=denominator>0)
            for i,j in itertools.combinations(range(len(METHODS)),2):
                diff=values[:,j]-values[:,i];valid=diff[np.isfinite(diff)]
                lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
                records.append(dict(Market=market,budget=k,metric=metric,
                    comparison=METHODS[j]+' minus '+METHODS[i],ci_low=lo,ci_high=hi,valid_draws=len(valid)))
    return records


def main(args):
    import torch
    if args.bootstrap<100 or min(args.budgets)<=0:raise ValueError('Use positive budgets and >=100 bootstrap draws')
    if not 0<=args.threshold<1 or not 0<=args.label_weight<=1 or not 0<=args.edge_weight<=1 or not 0<args.a<1:raise ValueError('Invalid settings')
    root=args.project.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    helper=(args.helper or root/'Theorem validation code/experiment_B_new.py').resolve()
    dataset=(args.dataset or root/'dataset/medium scale dataset/large_dataset_no_distribution_shift_fixed_min_max').resolve()
    checkpoint=(args.weights or root/'model_weights.pth').resolve()
    sys.path.insert(0,str(root));previous=Path.cwd()
    try:
        os.chdir(root)
        spec=importlib.util.spec_from_file_location('b2_budget_helper',helper)
        b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b)
        b.PROJECT_ROOT=root;b.OUT_DIR=str(out);b.set_seed(args.seed)
        b.PPR_ALPHA=args.a;b.SEED_NODE_THRE=args.threshold;b.CROSS_LABEL_WEIGHT=args.label_weight
        graphs=[b.Dataset(name,prefix=str(dataset)+os.sep) for name in b.GRAPH_NAMES]
        model=b.load_global_model(graphs,str(checkpoint));model.eval()
        b.validate_checkpoint(graphs,model,str(dataset),str(checkpoint),b.LOCAL_ROUNDS_B1,None,.02)
        hierarchy={};forward={};reverse={}
        for g in graphs:
            tr=g.train_idx.cpu().numpy();edges=g.edge_idx.cpu().numpy()
            hierarchy[g.name]=torch.from_numpy(b.account_labels(edges[tr],g.label.cpu().numpy()[tr],g.x.shape[0]))
            forward[g.name]=g.account_to_idx;reverse[g.name]=g.idx_to_account
        threshold_rows=[];budget_rows=[];intervals=[];total_boot=None;checks=[]
        for gi,g in enumerate(graphs):
            n=g.x.shape[0];edges=g.edge_idx.cpu().numpy();labels=g.label.cpu().numpy();tr=g.train_idx.cpu().numpy()
            with torch.no_grad():pred=b.get_edge_predictions(model,g).copy()
            pred[tr]=labels[tr]
            local=b.incident_scores(edges,pred,n)
            shared=b._build_cross_bank_label(graphs,g,hierarchy,forward,reverse).numpy()
            cross=np.clip((1-args.label_weight)*local+args.label_weight*shared,0,1)
            local_seeds=local>args.threshold;cross_seeds=cross>args.threshold
            seed_masks={m:(local_seeds if m in ['vanilla','weighted'] else cross_seeds) for m in METHODS}
            union=local_seeds|cross_seeds;eligible=~union
            known=(hierarchy[g.name].numpy()>0)|(shared>0)|union
            y=b.account_labels(edges,labels,n).astype(bool)
            ei=g.edge_idx.T.to(b.DEVICE);adj=torch.ones(len(edges),device=b.DEVICE)
            weighted=(1-args.edge_weight)*adj+args.edge_weight*torch.as_tensor(pred,dtype=torch.float32,device=b.DEVICE)
            scores={};flags={}
            for m in METHODS:
                if m=='no_diffusion':
                    scores[m]=cross.copy();flags[m]=cross_seeds.copy();clusters=[];failed=0
                else:
                    w=weighted if m in ['weighted','full'] else adj
                    scores[m],flags[m],clusters,failed=diffuse(b,ei,w,seed_masks[m],n,args.a)
                threshold_rows.append(dict(Market=g.name,Variant=m,N_seeds=int(seed_masks[m].sum()),
                    N_clusters=len(clusters) if m!='no_diffusion' else np.nan,
                    N_empty_clusters=sum(not y[list(c)].any() for c in clusters) if m!='no_diffusion' else np.nan,
                    **metrics(flags[m],y,seed_masks[m],known)))
                checks.append(dict(Market=g.name,Variant=m,nonconverged_seeds=failed))
                if args.verify_threshold and m!='no_diffusion':
                    old=b._run_ppr_variant(ei,w,local if m in ['vanilla','weighted'] else cross,n,seed_node_thre=args.threshold)
                    old_flag=np.zeros(n,dtype=bool)
                    for c in old.values():old_flag[c]=True
                    assert np.array_equal(old_flag,flags[m]),f'Threshold mismatch: {g.name}/{m}'
                ids=np.flatnonzero(eligible & (scores[m]>0));order=ids[np.lexsort((ids,-scores[m][ids]))]
                for k in args.budgets:
                    chosen=np.zeros(n,dtype=bool);chosen[order[:k]]=True
                    row=dict(Market=g.name,Variant=m,budget=k,candidate_accounts=int(eligible.sum()),
                        budget_filled=bool(len(order)>=k),eligible_malicious=int(y[eligible].sum()),
                        **metrics(chosen,y,seed_masks[m],known))
                    row['precision_at_k']=row['ratio'];row['recall_at_k']=row['malicious']/row['eligible_malicious'] if row['eligible_malicious'] else np.nan
                    budget_rows.append(row)
            safe=g.name.replace(' ','_')
            # Raw account identifiers omitted; pairing is by node within each market.
            np.savez_compressed(out/f'{safe}_account_scores.npz',truth=y,known=known,eligible=eligible,
                local_seeds=local_seeds,cross_seeds=cross_seeds,**scores)
            boot=bootstrap(scores,y,eligible,args.budgets,args.bootstrap,np.random.default_rng(np.random.SeedSequence([args.seed,gi])))
            total_boot=boot if total_boot is None else total_boot+boot
            intervals.extend(ci_rows(boot,g.name,args.budgets))
            print(f'{g.name}: scores, thresholds, budgets and paired bootstrap complete',flush=True)
            pd.DataFrame(threshold_rows).to_csv(out/'threshold_results.csv',index=False)
            pd.DataFrame(budget_rows).to_csv(out/'budget_results.csv',index=False)
        intervals.extend(ci_rows(total_boot,'Overall',args.budgets))
        for name,records,keys in [('threshold_results',threshold_rows,['Variant']),('budget_results',budget_rows,['Variant','budget'])]:
            frame=pd.DataFrame(records)
            sums=['flagged','malicious','supplied_seed_malicious','newly_recovered','nonseed_malicious_total','unknown_recovered','unknown_malicious_total']
            if name=='budget_results':sums+=['eligible_malicious']
            else:sums+=['N_seeds','N_clusters','N_empty_clusters']
            overall=frame.groupby(keys)[sums].sum(min_count=1).reset_index();overall['Market']='Overall'
            overall['ratio']=overall.malicious/overall.flagged.replace(0,np.nan)
            overall['nonseed_recall']=overall.newly_recovered/overall.nonseed_malicious_total.replace(0,np.nan)
            overall['unknown_recall']=overall.unknown_recovered/overall.unknown_malicious_total.replace(0,np.nan)
            if name=='budget_results':
                overall['precision_at_k']=overall.ratio
                overall['recall_at_k']=overall.malicious/overall.eligible_malicious.replace(0,np.nan)
            combined=pd.concat([frame,overall],ignore_index=True);combined.to_csv(out/f'{name}.csv',index=False)
            if name=='budget_results':point=combined
        intervals=pd.DataFrame(intervals)
        def difference(row):
            newer,older=row.comparison.split(' minus ')
            cells=point[(point.Market==row.Market)&(point.budget==row.budget)].set_index('Variant')
            col=row.metric+'_at_k';return cells.loc[newer,col]-cells.loc[older,col]
        intervals['difference']=intervals.apply(difference,axis=1)
        intervals.to_csv(out/'paired_budget_differences.csv',index=False)
        pd.DataFrame(checks).to_csv(out/'convergence_checks.csv',index=False)
        meta=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            ranking='maximum normalized per-seed PPR score; zero-score accounts not selected; ties by node index',
            budget='k per market; all methods exclude union of local and cross-bank PPR seeds; overall is ratio of summed counts',
            bootstrap='paired account-row resampling within market with reranking, conditional on fixed scores; independent strata across markets',
            limitations='Does not model graph dependence, shared identities across markets, retraining, or seed uncertainty. CIs pointwise, not multiplicity adjusted. Labels from all edges: descriptive recovery, not held-out node recall.',
            baseline='no_diffusion uses identical cross evidence and threshold; its flagged set equals full-method seeds by construction',
            discovery='newly_recovered excludes own supplied seeds; unknown_recovered additionally excludes all local training-positive and shared-label accounts',
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
        (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    finally:os.chdir(previous)


def self_test():
    y=np.array([1,1,0,1],bool);seed=np.array([1,0,0,0],bool);sel=np.array([1,1,1,0],bool)
    r=metrics(sel,y,seed,seed);assert r['supplied_seed_malicious']==1 and r['newly_recovered']==1 and r['nonseed_recall']==.5
    scores={m:np.array([1.,.8,.2,.1]) for m in METHODS}
    boot=bootstrap(scores,y,~seed,[1,2],100,np.random.default_rng(1))
    assert np.array_equal(boot[:,0],boot[:,4]);assert (boot[:,:,0,0]==1).all()
    assert (boot[:,:,:,1]<=boot[:,:,:,0]).all()
    print('PASS: discovery accounting, nonseed denominator, paired resampling/reranking, exact budgets')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('./src'))
    p.add_argument('--helper',type=Path);p.add_argument('--dataset',type=Path);p.add_argument('--weights',type=Path)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'B2_budget_discovery_results')
    p.add_argument('--budgets',type=int,nargs='+',default=[500,1000,1500,2000]);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--threshold',type=float,default=.85);p.add_argument('--label-weight',type=float,default=.1)
    p.add_argument('--edge-weight',type=float,default=.1);p.add_argument('--a',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--verify-threshold',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:main(args)
