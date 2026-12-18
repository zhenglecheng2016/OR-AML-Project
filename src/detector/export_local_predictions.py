"""Add local predictions to a verified frozen federated cache.

Uses the existing experiment_B_new.py training protocol, checks graph/row/split
alignment, and saves each local checkpoint. New training produces new estimates.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from paired_auprc import save_json, sha256, validate_arrays, verified_manifest


def check_graph(graph, cached):
    checks = dict(edges=graph.edge_idx.cpu().numpy(),
                  labels=graph.label.cpu().numpy().reshape(-1),
                  train_idx=graph.train_idx.cpu().numpy(),
                  test_idx=graph.test_idx.cpu().numpy(),
                  accounts=np.array([str(graph.idx_to_account[i]) for i in range(graph.x.shape[0])]),
                  features=graph.edge_attrs.cpu().numpy(), node_features=graph.x.cpu().numpy())
    for key, actual in checks.items():
        if key not in cached or not np.array_equal(actual, cached[key]):
            raise ValueError(f'{graph.name}: graph/cache mismatch for {key}')


def main(args):
    if args.local_rounds < 1 or args.seed < 0:
        raise ValueError('Positive local rounds and nonnegative seed required')
    project, dataset = args.project.resolve(), args.dataset.resolve()
    cache, output = args.cache.resolve(), args.output.resolve()
    manifest, paths = verified_manifest(cache)
    mapping = (json.loads(args.local_checkpoints.read_text(encoding='utf-8-sig'))
               if args.local_checkpoints else {})
    if args.local_checkpoints:
        if set(mapping) != {r['market'] for r in manifest['records']}:
            raise ValueError('Checkpoint mapping must cover every market exactly')
        # Demo manifests can move with the project across operating systems.
        mapping = {market: str((args.local_checkpoints.parent / p).resolve())
                   for market, p in mapping.items()}
        if any(not Path(p).is_file() for p in mapping.values()):
            raise ValueError('Checkpoint mapping contains a missing file')
    # Check every input before starting any expensive training.
    for record, path in zip(manifest['records'], paths):
        graph_path = dataset / f"{record['market']}_graph.npz"
        if sha256(graph_path) != record['source_graph_sha256']:
            raise ValueError(f'Dataset differs from frozen cache: {graph_path}')
        with np.load(path, allow_pickle=False) as data:
            validate_arrays(data, require_local=False)
    helper = project / 'Theorem validation code/experiment_B_new.py'
    import torch
    original_directory = Path.cwd()
    sys.path.insert(0, str(project))
    try:
        os.chdir(project)
        spec = importlib.util.spec_from_file_location('detector_training_helper', helper)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        output.mkdir(parents=True, exist_ok=False)
        result = dict(manifest)
        result.update(records=[], parent_cache=str(cache),
                      parent_manifest_sha256=sha256(cache / 'cache_manifest.json'),
                      local_model='newly retrained' if args.train_local else 'supplied checkpoint mapping',
                      seed=args.seed, local_rounds=args.local_rounds if args.train_local else None,
                      local_training=dict(local_epochs=module.LOCAL_EPOCHS, lr=module.LR,
                                          weight_decay=module.WEIGHT_DECAY,
                                          optimizer='Adam persisted across local rounds') if args.train_local else None,
                      local_helper_sha256=sha256(helper),
                      local_source_hashes={name: sha256(project / name)
                                           for name in ('model.py', 'main.py', 'utils.py')},
                      export_script_sha256=sha256(__file__), torch_version=str(torch.__version__),
                      numpy_version=np.__version__, device=str(module.DEVICE), complete=False)
        for record, path in zip(manifest['records'], paths):
            with np.load(path, allow_pickle=False) as raw:
                data = {key: raw[key] for key in raw.files}
            module.set_seed(args.seed)
            graph = module.Dataset(record['market'], prefix=str(dataset) + os.sep)
            check_graph(graph, data)
            if args.train_local:
                # Match the historical B1 reset immediately before local model creation.
                module.set_seed(args.seed)
                model = module.train_local_only_model(graph, rounds=args.local_rounds)
                checkpoint = output / f"{record['market']}_local.pth"
                torch.save(model.state_dict(), checkpoint)
            else:
                checkpoint = Path(mapping[record['market']])
                model = module.load_global_model([graph], str(checkpoint))
            data['local'] = module.get_edge_predictions(model, graph)
            validate_arrays(data)
            filename = Path(record['cache']).name
            np.savez_compressed(output / filename, **data)
            updated = dict(record, cache=filename, cache_sha256=sha256(output / filename),
                           local_checkpoint=str(checkpoint), local_checkpoint_sha256=sha256(checkpoint))
            preprocessing = dataset / f"{record['market']}_xlist.npz"
            updated['local_preprocessing_sha256'] = sha256(preprocessing)
            result['records'].append(updated)
            save_json(output / 'partial_manifest.json', result)
            print(f"Saved local predictions and checkpoint: {record['market']}", flush=True)
            del model, graph, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        result['complete'] = True
        save_json(output / 'cache_manifest.json', result)
    finally:
        os.chdir(original_directory)
    print(f'Completed prediction cache: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('./src'))
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('./results/generated_scores'))
    parser.add_argument('--output', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train-local', action='store_true')
    group.add_argument('--local-checkpoints', type=Path, help='JSON market -> absolute checkpoint path')
    parser.add_argument('--local-rounds', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=42)
    main(parser.parse_args())
