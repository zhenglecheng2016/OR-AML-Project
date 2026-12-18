import argparse
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'detector'))
from paired_auprc import verified_manifest,validate_arrays,compare,sha256

OUT=Path('results/generated_audit')
CACHE=Path('results/generated_scores')
DATASET=Path('data/benchmark_20_80')
REFERENCE_RF=None
def metrics(y,s,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(n=len(y),positive=int(y.sum()),AP=average_precision_score(y,s),AUC=roc_auc_score(y,s),TypeI=fp/(tn+fp),TypeII=fn/(tp+fn),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),alerts=int(p.sum()))
def load():
    manifest,paths=verified_manifest(CACHE);data=[]
    for rec,path in zip(manifest['records'],paths):
        d=dict(np.load(path));validate_arrays(d)
        d['name']=rec['market']; d['pair']=pd.MultiIndex.from_arrays(d['accounts'][d['edges']].T)
        data.append(d)
    return manifest,data
def overlap(data):
    alltrain=set().union(*(set(d['pair'][d['train_idx']]) for d in data))
    rows=[]; removed=[]
    for d in data:
        test=d['test_idx']; mask=d['pair'][test].isin(alltrain);d['keep']=~mask
        np.savez_compressed(OUT/(d['name']+'_exclusion.npz'),test_idx=test,keep=~mask)
        y=d['labels'][test]
        rows.append(dict(market=d['name'],test=len(test),excluded=int(mask.sum()),excluded_licit=int(((y==0)&mask).sum()),excluded_illicit=int(((y==1)&mask).sum()),remaining=int((~mask).sum()),remaining_illicit=int(y[~mask].sum())))
        removed.extend((a,b,int(l),d['name']) for (a,b),l in zip(d['pair'][test][mask],y[mask]))
    pd.DataFrame(rows).to_csv(OUT/'cross_market_exclusions.csv',index=False)
    pd.DataFrame(removed,columns=['from','to','label','market']).to_csv(OUT/'excluded_test_edges.csv',index=False)
    return rows
def detector():
    manifest,data=load();counts=overlap(data);rows=[]
    for cohort in ['original','excluded_overlap']:
        for method in ['local','federated']:
            ys=[];ss=[];ms=[]
            for d in data:
                ix=d['test_idx'] if cohort=='original' else d['test_idx'][d['keep']]
                y=d['labels'][ix];score=d[method][ix];m=metrics(y,score,score>=.5);ms.append(m);ys.append(y);ss.append(score)
                rows.append(dict(cohort=cohort,method=method,market=d['name'],**m))
            y=np.concatenate(ys);score=np.concatenate(ss)
            rows.append(dict(cohort=cohort,method=method,market='Overall (pooled)',**metrics(y,score,score>=.5)))
            rows.append(dict(cohort=cohort,method=method,market='Overall (macro)',**{k:float(np.mean([m[k] for m in ms])) for k in ['AP','AUC','TypeI','TypeII']}))
    pd.DataFrame(rows).to_csv(OUT/'detector_metrics.csv',index=False)
    markets=[(d['name'],d['labels'][d['test_idx'][d['keep']]],d['local'][d['test_idx'][d['keep']]],d['federated'][d['test_idx'][d['keep']]]) for d in data]
    print(pd.DataFrame(counts).to_string(index=False),flush=True)
    results,samples,zero=compare(markets,2000,42,True)
    pd.DataFrame(results).to_csv(OUT/'table9_filtered.csv',index=False)
    (OUT/'evaluation_provenance.json').write_text(json.dumps(dict(checkpoint=manifest['checkpoint_sha256'],input_manifest_sha256=sha256(CACHE/'cache_manifest.json'),exclusion='Remove each test market-edge row if its ordered account pair occurs in ANY market training set, irrespective of class; match account IDs, not market-local node indices.',threshold=.5,bootstrap_draws=2000,seed=42,training='Frozen detector scores; no retraining',cache_manifest=manifest),indent=2))
def rf():
    manifest,data=load();overlap(data)
    dataset=DATASET
    for d,rec in zip(data,manifest['records']):
        p=dataset/(d['name']+'_graph.npz');assert sha256(p)==rec['source_graph_sha256']
        with np.load(p,allow_pickle=True) as g:
            x=g['feat'][:,:-1].astype(np.float32);u,v=g['edges'].T;f=g['edge_attrs'].astype(np.float32)
            d['X']=np.concatenate([x[u],x[v]-x[u],f],axis=1)
    rows=[];checks=[]
    for setting,n,depth in [('separate',500,30),('together',500,30)]:
        old=pd.read_csv(REFERENCE_RF / ('rf_comparison_'+setting+'.csv')) if REFERENCE_RF else None
        model=RandomForestClassifier(n_estimators=n,max_depth=depth,n_jobs=-1,random_state=42)
        if setting=='together':
            print('Fit pooled RF',flush=True)
            model.fit(np.concatenate([d['X'][d['train_idx']] for d in data]),np.concatenate([d['labels'][d['train_idx']] for d in data]))
        collector={}
        for d in data:
            if setting=='separate':
                print('Fit separate RF',d['name'],flush=True)
                model.fit(d['X'][d['train_idx']],d['labels'][d['train_idx']])
            test=d['test_idx']; scores=model.predict_proba(d['X'][test])[:,1]
            np.savez_compressed(OUT/(setting+'_'+d['name']+'_rf.npz'),test_idx=test,labels=d['labels'][test],scores=scores)
            for cohort in ['original','excluded_overlap']:
                mask=np.ones(len(test),bool) if cohort=='original' else d['keep']
                y=d['labels'][test][mask];score=scores[mask];edge_ids=test[mask]
                k=int((d['federated'][test][mask]>=.5).sum())
                top=np.zeros(len(score),bool);top[np.lexsort((edge_ids,-score))[:k]]=True
                for rule,pred in [('threshold_0.5',score>=.5),('matched_top_k',top)]:
                    m=metrics(y,score,pred);rows.append(dict(setting=setting,cohort=cohort,market=d['name'],rule=rule,k=k,**m))
                    collector.setdefault((cohort,rule),[]).append((y,score,pred,m))
                    if cohort=='original' and old is not None:
                        oldrow=old[old.GraphName.eq(d['name'])&old.DecisionRule.eq(rule)].iloc[0]
                        checks.append(dict(setting=setting,market=d['name'],rule=rule,AP_difference=m['AP']-oldrow.AP,TypeI_difference=m['TypeI']-oldrow.Type1,TypeII_difference=m['TypeII']-oldrow.Type2,counts_match=bool(all(m[a]==oldrow[a] for a in ['TN','FP','FN','TP']))))
        for (cohort,rule),vals in collector.items():
            y,score,pred=[np.concatenate([v[j] for v in vals]) for j in range(3)]
            rows.append(dict(setting=setting,cohort=cohort,market='Overall (pooled)',rule=rule,**metrics(y,score,pred)))
            rows.append(dict(setting=setting,cohort=cohort,market='Overall (macro)',rule=rule,**{k:float(np.mean([v[3][k] for v in vals])) for k in ['AP','AUC','TypeI','TypeII']}))
    pd.DataFrame(rows).to_csv(OUT/'table7_rf_filtered.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'rf_reproduction_checks.csv',index=False)
    print(pd.DataFrame(checks).to_string(index=False),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Audit cross-market test/train copies using freshly exported detector scores.')
    parser.add_argument('mode',choices=['detector','rf'])
    parser.add_argument('--cache',type=Path,default=CACHE)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--reference-rf',type=Path,help='Optional RF CSV directory from the same graph split and configuration')
    args=parser.parse_args()
    CACHE=args.cache.resolve(); DATASET=args.dataset.resolve(); OUT=args.output.resolve()
    REFERENCE_RF=args.reference_rf.resolve() if args.reference_rf else None
    OUT.mkdir(parents=True,exist_ok=False)
    detector() if args.mode=='detector' else rf()
