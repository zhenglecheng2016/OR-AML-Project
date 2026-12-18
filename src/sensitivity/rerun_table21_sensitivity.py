"""Rerun sensitivity with the exact threshold evaluator and direct checkpoint scoring."""
import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

MARKETS=['US bank','Germany Bank','France Bank','Italy Bank','Spain Bank','China Bank','Rest_countries']
METHODS=['vanilla','weighted','seeds_only','full']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module
def main(args):
    project=args.project.resolve();dataset=args.dataset.resolve();out=args.output.resolve()
    weights=args.weights.resolve();reference=args.reference.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(project));old=Path.cwd();os.chdir(project)
    try:
        b=load_module(project/'Theorem validation code/experiment_B_new.py','table21_sensitivity_helper')
        e=load_module(project/'Theorem validation code/evaluate_B2_budget_discovery.py','table21_sensitivity_evaluator')
        b.set_seed(42)
        graphs=[b.Dataset(name,prefix=str(dataset)+os.sep) for name in MARKETS]
        model=b.load_global_model(graphs,str(weights))
        hierarchy={};fwd={};rev={}
        for g in graphs:
            edges=g.edge_idx.cpu().numpy();train=g.train_idx.cpu().numpy();labels=g.label.cpu().numpy()
            hierarchy[g.name]=torch.from_numpy(b.account_labels(edges[train],labels[train],g.x.shape[0]))
            fwd[g.name]=g.account_to_idx;rev[g.name]=g.idx_to_account
        baseline=pd.read_csv(reference/'threshold_results.csv')
        rows=[]
        for gi,g in enumerate(graphs):
            pred=b.get_edge_predictions(model,g)
            edges=g.edge_idx.cpu().numpy();labels=g.label.cpu().numpy();train=g.train_idx.cpu().numpy()
            pred[train]=labels[train]
            n=g.x.shape[0];truth=b.account_labels(edges,labels,n).astype(bool)
            local=b.incident_scores(edges,pred,n)
            shared=b._build_cross_bank_label(graphs,g,hierarchy,fwd,rev).numpy()
            cross=np.clip(.9*local+.1*shared,0,1)
            ei=g.edge_idx.T.to(b.DEVICE);adj=torch.ones(len(edges),device=b.DEVICE)
            weighted=.9*adj+.1*torch.as_tensor(pred,dtype=torch.float32,device=b.DEVICE)
            settings=[('alpha',v,.85,v,0,0) for v in [.10,.15,.20]]
            settings += [('tau',v,v,.10,0,0) for v in [.70,.80,.85,.90]]
            settings += [('contamination',v,.85,.10,d,v) for v in [0,.10,.25] for d in range(10 if v else 1)]
            for sweep,value,tau,a,draw,contamination in settings:
                masks={'vanilla':local>tau,'weighted':local>tau,'seeds_only':cross>tau,'full':cross>tau}
                if contamination:
                    # Fixed random streams per market, setting and draw; pair weighted/unweighted arms.
                    rng=np.random.default_rng(np.random.SeedSequence([42,gi,int(value*100),draw]))
                    for pair in [('vanilla','weighted'),('seeds_only','full')]:
                        original=masks[pair[0]].copy();selected=np.flatnonzero(original)
                        count=max(1,int(len(selected)*contamination)) if len(selected) else 0
                        if count:
                            removed=rng.choice(selected,size=count,replace=False)
                            inserted=rng.choice(np.flatnonzero(~original),size=count,replace=False)
                            original[removed]=False;original[inserted]=True
                        for method in pair:masks[method]=original
                for method in METHODS:
                    w=weighted if method in ['weighted','full'] else adj
                    _,flag,clusters,failed=e.diffuse(b,ei,w,masks[method],n,a)
                    report=e.metrics(flag,truth,masks[method],np.zeros(n,bool))
                    rows.append(dict(Sweep=sweep,Value=value,Draw=draw,Market=g.name,Variant=method,
                        alpha=a,tau=tau,omega=.1,lambda_weight=.1,contamination=contamination,
                        N_seeds=int(masks[method].sum()),N_clusters=len(clusters),
                        N_empty_clusters=sum(not truth[list(c)].any() for c in clusters),
                        flagged=report['flagged'],malicious=report['malicious'],ratio=report['ratio'],
                        nonconverged_seeds=failed))
                if sweep=='alpha' and value==.10:
                    for method in METHODS:
                        actual=next(r for r in rows if r['Sweep']=='alpha' and r['Value']==.10 and r['Market']==g.name and r['Variant']==method)
                        expected=baseline[(baseline.Market==g.name)&(baseline.Variant==method)].iloc[0]
                        assert all(actual[k]==expected[k] for k in ['flagged','malicious','N_seeds','N_clusters','N_empty_clusters']), (g.name,method)
                print(g.name,sweep,value,draw,'done',flush=True)
            pd.DataFrame(rows).to_csv(out/'market_trials_partial.csv',index=False)
        frame=pd.DataFrame(rows);frame.to_csv(out/'market_trials.csv',index=False)
        overall=frame.groupby(['Sweep','Value','Draw','Variant'],as_index=False)[['N_seeds','N_clusters','N_empty_clusters','flagged','malicious','nonconverged_seeds']].sum()
        overall['ratio']=overall.malicious/overall.flagged
        overall.to_csv(out/'overall_trials.csv',index=False)
        (out/'provenance.json').write_text(json.dumps(dict(checkpoint_sha256=sha(weights),reference_metadata_sha256=sha(reference/'metadata.json'),evaluator_sha256=sha(project/'Theorem validation code/evaluate_B2_budget_discovery.py'),baseline_reproduced=True,seed=42,contamination='replace a fraction of positive seed identities with the same number of nonseeds, pairing methods within each draw',ratio='pooled malicious/flagged'),indent=2))
        print('Finished',out,flush=True)
    finally:os.chdir(old)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path('./src'))
    p.add_argument('--dataset',type=Path,default=Path('./data/benchmark_20_80'))
    p.add_argument('--reference',type=Path,default=Path('./results/reruns_corrected/discovery'))
    p.add_argument('--weights',type=Path,default=Path('./data/checkpoints/model_weights.pth'))
    p.add_argument('--output',type=Path,default=Path('./results/new_sensitivity'))
    main(p.parse_args())
