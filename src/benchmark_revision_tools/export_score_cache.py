"""Export raw predictions, edge memberships and splits for tasks 5--7.
Local predictions require explicit --train-local, or externally supplied caches;
new training is NOT the historical Table 16 checkpoint.
"""
import argparse,importlib.util,os,sys
from pathlib import Path
import numpy as np
from common import fresh,sha,save_json,classify_edges,assert_split

def main(a):
    import torch
    # Resolve CLI paths consistently against the caller's directory, before chdir.
    root=a.project.resolve();dataset=a.dataset.resolve();weights=a.weights.resolve();patterns=a.patterns.resolve()
    mapping_file=a.local_checkpoints.resolve() if a.local_checkpoints else None
    if a.local_rounds<1 or a.seed<0:raise ValueError('Positive local rounds/nonnegative seed required')
    local_paths=__import__('json').loads(mapping_file.read_text(encoding='utf-8-sig')) if mapping_file else {}
    local_paths={market: str((Path(path) if Path(path).is_absolute() else mapping_file.parent/Path(path)).resolve())
                 for market,path in local_paths.items()}
    out=fresh(a.output);sys.path.insert(0,str(root));old=Path.cwd()
    try:
        os.chdir(root)
        helper=root/'Theorem validation code/experiment_B_new.py'
        spec=importlib.util.spec_from_file_location('revision_B',helper);b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b)
        b.PROJECT_ROOT=root;b.set_seed(a.seed)
        memberships=b.load_group_memberships(patterns)
        graphs=[b.Dataset(name,prefix=str(dataset)+os.sep) for name in b.GRAPH_NAMES]
        model=b.load_global_model(graphs,str(weights));model.eval();records=[]
        if a.local_checkpoints and set(local_paths)!=set(b.GRAPH_NAMES):raise ValueError('Local checkpoint mapping must cover every market exactly')
        for g in graphs:
            n=g.x.shape[0];edges=g.edge_idx.cpu().numpy();labels=g.label.cpu().numpy().reshape(-1)
            # Read val_idx from source NPZ; Dataset need not expose all original indices.
            with np.load(dataset/f'{g.name}_graph.npz',allow_pickle=True) as raw:
                val=np.asarray(raw['val_idx'],dtype=int) if 'val_idx' in raw else np.empty(0,dtype=int)
            train=g.train_idx.cpu().numpy();test=g.test_idx.cpu().numpy();assert_split(train,val,test,len(edges))
            accounts=np.array([str(g.idx_to_account[i]) for i in range(n)])
            group,bg=classify_edges(edges,accounts,memberships)
            with torch.no_grad():pred=b.get_edge_predictions(model,g).reshape(-1)
            payload=dict(edges=edges,labels=labels,train_idx=train,val_idx=val,test_idx=test,
                group=group,background=bg,accounts=accounts,federated=pred,
                features=g.edge_attrs.cpu().numpy(),node_features=g.x.cpu().numpy())
            local_file=None
            if a.train_local or a.local_checkpoints:
                if a.train_local:
                    b.set_seed(a.seed);local=b.train_local_only_model(g,rounds=a.local_rounds)
                else:
                    local_file=Path(local_paths[g.name]).resolve();local=b.load_global_model([g],str(local_file))
                with torch.no_grad():payload['local']=b.get_edge_predictions(local,g).reshape(-1)
                if a.train_local:
                    local_file=out/f'{g.name}_local.pth';torch.save(local.state_dict(),local_file)
                del local
            filename=f'{g.name}_scores.npz';np.savez_compressed(out/filename,**payload)
            records.append(dict(market=g.name,cache=filename,cache_sha256=sha(out/filename),
                source_graph_sha256=sha(dataset/f'{g.name}_graph.npz'),
                split_sha256=__import__('hashlib').sha256(train.tobytes()+val.tobytes()+test.tobytes()).hexdigest(),
                n_validation=len(val),local_checkpoint=str(local_file) if local_file else None,
                local_checkpoint_sha256=sha(local_file) if local_file else None))
            print('Exported',g.name,flush=True)
        save_json(out/'cache_manifest.json',dict(records=records,checkpoint=str(weights),checkpoint_sha256=sha(weights),
            patterns=str(patterns),patterns_sha256=sha(patterns),helper_sha256=sha(helper),
            local_model='newly retrained' if a.train_local else ('supplied checkpoint mapping' if a.local_checkpoints else 'not available'),seed=a.seed,
            local_rounds=a.local_rounds if a.train_local else None,
            validation_provenance='UNVERIFIED: check exclusion from fitting/checkpoint selection and cross-market duplicates',
            background_definition='at most one endpoint belongs to any annotated group; two annotated endpoints in disjoint groups excluded'))
    finally:os.chdir(old)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path('./src'))
 p.add_argument('--dataset',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
 p.add_argument('--patterns',type=Path,default=Path('./data/HI-Small_patterns.txt.txt'))
 p.add_argument('--output',type=Path,required=True);group=p.add_mutually_exclusive_group();group.add_argument('--train-local',action='store_true');group.add_argument('--local-checkpoints',type=Path,help='JSON market -> local checkpoint path relative to this manifest')
 p.add_argument('--local-rounds',type=int,default=1500);p.add_argument('--seed',type=int,default=42)
 main(p.parse_args())
