"""Controlled B2 mixing-weight and edge-score noise sweep; original scripts are not modified.
Gaussian noise is applied ONLY to non-training edge scores for transition weights.
Seeds and training labels are fixed. Clipping changes the noise distribution:
this is an empirical robustness test, not a direct theorem validation.
Lambda=1 removes baseline adjacency weights; the existing PPR redistributes
zero-outdegree (dangling) mass to the current seed. Noise draws are paired
across lambdas and weighted variants. Unweighted baselines and seeds stay fixed.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import numpy as np
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def noisy_scores(clean, eligible, sigma, z):
    clean = np.asarray(clean, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool)
    z = np.asarray(z, dtype=np.float64)
    if clean.shape != eligible.shape or clean.shape != z.shape:
        raise ValueError('Score, mask, and noise shapes must agree')
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('sigma must be finite and nonnegative')
    if not np.isfinite(clean).all() or ((clean < 0) | (clean > 1)).any():
        raise ValueError('Clean predictions must be finite probabilities')
    if not np.isfinite(z).all():
        raise ValueError('Noise must be finite')
    result = clean.copy()
    raw = clean[eligible] + sigma * z[eligible]
    result[eligible] = np.clip(raw, 0, 1)
    delta = result[eligible] - clean[eligible]
    stats = dict(N_perturbed_edges=int(eligible.sum()),
                 Effective_noise_mean=float(delta.mean()) if delta.size else 0.,
                 Effective_noise_sd=float(delta.std()) if delta.size else 0.,
                 Effective_noise_rmse=float(np.sqrt(np.mean(delta**2))) if delta.size else 0.,
                 Clipped_fraction=float(np.mean((raw < 0) | (raw > 1))) if raw.size else 0.)
    return result, stats


def aggregate(rows):
    import pandas as pd
    counts = ['N_accounts_flagged', 'N_malicious', 'N_empty_clusters', 'N_clusters',
              'N_seeds', 'N_true_malicious_accounts']
    result = rows.groupby(['Lambda', 'Sigma', 'Repeat', 'Variant'], as_index=False)[counts].sum()
    result['Market'] = 'Overall'
    result['Malicious_ratio'] = result.N_malicious / result.N_accounts_flagged.replace(0, np.nan)
    result['Malicious_ratio'] = result.Malicious_ratio.fillna(0)
    result['Malicious_account_recall_all_edges'] = result.N_malicious / result.N_true_malicious_accounts.replace(0, np.nan)
    return result


def summarize(frame):
    metrics = ['N_accounts_flagged', 'N_malicious', 'N_empty_clusters', 'N_clusters',
               'Malicious_ratio', 'Malicious_account_recall_all_edges']
    out = frame.groupby(['Market', 'Lambda', 'Sigma', 'Variant'])[metrics].agg(['mean', 'std', 'count'])
    out.columns = ['_'.join(c) for c in out.columns]
    return out.reset_index()


def main(args):
    import pandas as pd
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if args.repeats < 2 or args.seed < 0:
        raise ValueError('Use at least two repeats and a nonnegative seed')
    if any(not np.isfinite(x) or x < 0 for x in args.sigmas):
        raise ValueError('Noise levels must be finite and nonnegative')
    if not 0 <= args.seed_threshold < 1 or not 0 <= args.cross_label_weight <= 1:
        raise ValueError('Invalid seed settings')
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in args.lambdas) or not 0 < args.ppr_alpha < 1:
        raise ValueError('Invalid edge weight or restart probability')
    sigmas = sorted(set([0.] + args.sigmas))
    lambdas = sorted(set(args.lambdas))
    caller = Path.cwd()
    project = args.project.expanduser().resolve()
    def project_path(value):
        value = Path(value).expanduser()
        return (value if value.is_absolute() else caller / value).resolve()
    dataset = project_path(args.dataset or 'dataset/medium scale dataset/large_dataset_no_distribution_shift_fixed_min_max')
    weights = project_path(args.weights or 'model_weights.pth')
    output = project_path(args.output)
    # Refuse accidental overwrite of a previous run.
    if not os.path.exists(str(output)):
        output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(project))
    previous = Path.cwd()
    try:
        os.chdir(project)  # Existing project's data helpers use relative paths.
        helper = Path(__file__).resolve().with_name('experiment_B_new.py')
        spec = importlib.util.spec_from_file_location('experiment_B_noise_helper', helper)
        b = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = b
        spec.loader.exec_module(b)
        b.PROJECT_ROOT = project
        print(f'Project: {project}; helper: {helper}; output: {output}', flush=True)
        b.set_seed(args.seed)
        b.PPR_ALPHA = args.ppr_alpha
        graphs = [b.Dataset(name, prefix=str(dataset) + os.sep) for name in b.GRAPH_NAMES]
        model = b.load_global_model(graphs, str(weights))
        model.eval()
        b.OUT_DIR = str(output)
        b.SEED_NODE_THRE = args.seed_threshold
        b.CROSS_LABEL_WEIGHT = args.cross_label_weight
        b.validate_checkpoint(graphs, model, str(dataset), str(weights), b.LOCAL_ROUNDS_B1, None, .02)
        hierarchy, account_maps, reverse_maps = {}, {}, {}
        for g in graphs:
            edges = g.edge_idx.cpu().numpy()
            train = g.train_idx.cpu().numpy()
            hierarchy[g.name] = torch.from_numpy(b.account_labels(edges[train], g.label.cpu().numpy()[train], g.x.shape[0]))
            account_maps[g.name], reverse_maps[g.name] = g.account_to_idx, g.idx_to_account
        records, diagnostics = [], []
        for market_index, g in enumerate(graphs):
            n = g.x.shape[0]
            edges = g.edge_idx.cpu().numpy()
            train = g.train_idx.cpu().numpy()
            labels = g.label.cpu().numpy()
            with torch.no_grad():
                clean = b.get_edge_predictions(model, g).copy()
            clean[train] = labels[train]
            eligible = np.ones(len(clean), dtype=bool)
            eligible[train] = False
            local = b.incident_scores(edges, clean, n)
            shared = b._build_cross_bank_label(graphs, g, hierarchy, account_maps, reverse_maps).numpy()
            cross = np.clip((1-args.cross_label_weight)*local + args.cross_label_weight*shared, 0, 1)
            truth = b.account_labels(edges, labels, n)
            adjacency = torch.ones(len(edges), device=b.DEVICE)
            edge_idx = g.edge_idx.T.to(b.DEVICE)
            def evaluate(variant, edge_weights, seeds):
                clusters = b._run_ppr_variant(edge_idx, edge_weights, seeds, n,
                                             seed_node_thre=args.seed_threshold)
                flagged, malicious, empty, ratio = b._cluster_stats(clusters, truth)
                return dict(Market=g.name, Variant=variant, N_seeds=int((seeds > args.seed_threshold).sum()),
                            N_accounts_flagged=flagged, N_malicious=malicious,
                            N_empty_clusters=empty, N_clusters=len(clusters), Malicious_ratio=ratio,
                            N_true_malicious_accounts=int(truth.sum()),
                            Malicious_account_recall_all_edges=malicious/truth.sum() if truth.sum() else np.nan)
            fixed = [evaluate('vanilla', adjacency, local), evaluate('vcross', adjacency, cross)]
            zero = {}
            for lam in lambdas:
                clean_weight = (1-lam)*adjacency + lam*torch.as_tensor(clean, dtype=torch.float32, device=b.DEVICE)
                zero[lam] = [evaluate('weighted', clean_weight, local), evaluate('crossbank_ppr', clean_weight, cross)]
            for repeat in range(args.repeats):
                # Same standardized draw across levels; independent across markets/repeats.
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, market_index, repeat]))
                z = rng.standard_normal(len(clean))
                for sigma in sigmas:
                    perturbed, stats = noisy_scores(clean, eligible, sigma, z)
                    diagnostics.append(dict(Market=g.name, Sigma=sigma, Repeat=repeat, **stats))
                    for lam in lambdas:
                        if sigma == 0:
                            dynamic = zero[lam]
                        else:
                            weighted = (1-lam)*adjacency + lam*torch.as_tensor(perturbed, dtype=torch.float32, device=b.DEVICE)
                            dynamic = [evaluate('weighted', weighted, local), evaluate('crossbank_ppr', weighted, cross)]
                        records.extend(dict(row, Lambda=lam, Sigma=sigma, Repeat=repeat) for row in fixed + dynamic)
                print(f'{g.name}: trial {repeat+1}/{args.repeats}', flush=True)
            pd.DataFrame(records).to_csv(output / 'country_trials_partial.csv', index=False)
        country = pd.DataFrame(records)
        overall = aggregate(country)
        country.to_csv(output / 'country_trials.csv', index=False)
        overall.to_csv(output / 'overall_trials.csv', index=False)
        pd.DataFrame(diagnostics).to_csv(output / 'noise_diagnostics.csv', index=False)
        summary = summarize(pd.concat([country, overall], ignore_index=True))
        summary.to_csv(output / 'noise_summary.csv', index=False)
        # Paired differences: a negative ratio difference alone is not theorem failure.
        pairs = []
        for (market, lam, sigma, repeat), block in pd.concat([country, overall]).groupby(['Market','Lambda','Sigma','Repeat']):
            by = block.set_index('Variant')
            for variant, baseline in [('weighted','vanilla'), ('crossbank_ppr','vcross')]:
                pairs.append(dict(Market=market, Lambda=lam, Sigma=sigma, Repeat=repeat, Comparison=f'{variant}_minus_{baseline}',
                                  Delta_ratio=by.loc[variant,'Malicious_ratio']-by.loc[baseline,'Malicious_ratio'],
                                  Delta_malicious=by.loc[variant,'N_malicious']-by.loc[baseline,'N_malicious']))
        pd.DataFrame(pairs).to_csv(output / 'paired_differences.csv', index=False)
        # Noise-vs-clean differences at the same lambda, market and repeat.
        joined = pd.concat([country, overall], ignore_index=True)
        clean_rows = joined[joined.Sigma.eq(0)]
        paired = joined[joined.Sigma.ne(0)].merge(clean_rows,
                    on=['Market','Lambda','Repeat','Variant'], suffixes=('', '_clean'), validate='many_to_one')
        for metric in ['Malicious_ratio','N_malicious','N_accounts_flagged','N_empty_clusters']:
            paired['Delta_'+metric] = paired[metric] - paired[metric+'_clean']
        paired.to_csv(output/'noise_minus_clean.csv', index=False)
        labels_plot = {'vanilla':'Vanilla PPR', 'weighted':'Weighted PPR', 'vcross':'PPR + cross-bank seeds', 'crossbank_ppr':'Cross-bank PPR'}
        for sigma in sigmas:
            fig, axes = plt.subplots(2, 2, figsize=(12,8))
            for ax, metric in zip(axes.flat, ['N_accounts_flagged','N_malicious','N_empty_clusters','Malicious_ratio']):
                for variant, title in labels_plot.items():
                    sub = summary[(summary.Market=='Overall') & (summary.Variant==variant) & (summary.Sigma==sigma)].sort_values('Lambda')
                    x, y, sd = sub.Lambda.to_numpy(), sub[metric+'_mean'].to_numpy(), sub[metric+'_std'].fillna(0).to_numpy()
                    ax.plot(x, y, marker='o', label=title)
                    ax.fill_between(x, y-sd, y+sd, alpha=.12)
                ax.set(xlabel='Prediction mixing weight lambda', ylabel=metric.replace('_',' '))
                ax.set_xticks(lambdas)
                ax.legend(fontsize=8)
            fig.suptitle(f'Fixed seeds; sigma={sigma:g}; mean and \u00B1 1 SD across noise draws')
            fig.tight_layout()
            fig.savefig(output/f'Figure3_lambda_sigma_{sigma:g}.png', dpi=250)
            fig.savefig(output/f'Figure3_lambda_sigma_{sigma:g}.pdf')
            plt.close(fig)
        # Paired comparison isolates transition weighting: negative means worse ratio than unweighted.
        pairs_df = pd.DataFrame(pairs)
        fig, ax = plt.subplots(figsize=(8,5))
        for sigma in sigmas:
            for comparison in pairs_df.Comparison.unique():
                sub = pairs_df[(pairs_df.Market=='Overall') & (pairs_df.Sigma==sigma) & (pairs_df.Comparison==comparison)]
                g = sub.groupby('Lambda').Delta_ratio.agg(['mean','std']).sort_index()
                ax.errorbar(g.index, g['mean'], yerr=g['std'].fillna(0), marker='o', capsize=3,
                            label=f'{comparison}; sigma={sigma:g}')
        ax.axhline(0,color='black',lw=1)
        ax.set(xlabel='Prediction mixing weight lambda',ylabel='Overall malicious-ratio difference',
               title='Transition-weighting effect: mean \u00B1 1 SD (not CI)')
        ax.set_xticks(lambdas)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output/'Figure3_lambda_paired_effect.png',dpi=250)
        fig.savefig(output/'Figure3_lambda_paired_effect.pdf')
        plt.close(fig)
        metadata = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, sigmas=sigmas, lambdas=lambdas,
                        score_formula='clip(clean_prediction + sigma * Z, 0, 1) on non-training edges only',
                        weight_formula='(1-lambda)*A + lambda*noisy_prediction',
                        seeds='Fixed from unperturbed scores and shared training labels; convex mixture',
                        overall='Ratio of summed country counts; not globally deduplicated',
                        uncertainty='Noise draws only; detector, graph and split fixed; SD bands are not CI',
                        limitation='Injected sigma is not theorem rho; clipping introduces bias; no automatic reliability pass/fail',
                        source_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
                        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
        (output/'noise_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        print(f'Saved results to {output}')
    finally:
        os.chdir(previous)


def self_test():
    import pandas as pd
    clean = np.array([0., .5, 1., .3])
    mask = np.array([True,True,True,False])
    z = np.array([-1.,1.,1.,99.])
    zero,_ = noisy_scores(clean,mask,0,z)
    assert np.array_equal(zero,clean)
    noisy,stats = noisy_scores(clean,mask,.2,z)
    assert np.allclose(noisy,[0,.7,1,.3]) and np.array_equal(clean,[0,.5,1,.3])
    assert np.isclose(stats['Clipped_fraction'],2/3)
    assert stats['N_perturbed_edges']==3
    for bad in [-1,float('nan')]:
        try: noisy_scores(clean,mask,bad,z)
        except ValueError: pass
        else: raise AssertionError('Invalid sigma accepted')
    rows=[]
    for flagged,malicious in [(10,8),(90,9)]:
        rows.append(dict(Lambda=.1,Sigma=0,Repeat=0,Variant='vanilla',N_accounts_flagged=flagged,N_malicious=malicious,
                         N_empty_clusters=0,N_clusters=1,N_seeds=1,N_true_malicious_accounts=20))
    overall=aggregate(pd.DataFrame(rows))
    assert np.isclose(overall.Malicious_ratio.iloc[0],.17)  # Not the macro mean .45.
    duplicated = pd.concat([pd.DataFrame(rows), pd.DataFrame(rows).assign(Lambda=1.)], ignore_index=True)
    grouped = aggregate(duplicated)
    assert len(grouped)==2 and np.allclose(grouped.Malicious_ratio,.17)
    for lam in [.1,.3,.5, 1.]:
        w=(1-lam)+lam*noisy
        assert np.all(w >= 1-lam) and np.all(w <= 1)
    assert np.array_equal((1-1.)+1.*noisy,noisy)
    print('PASS: zero noise, clipping, label preservation, aggregation separated by lambda, weight bounds and lambda=1')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--project',type=Path,default=PROJECT_ROOT)
    p.add_argument('--dataset',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--output',type=Path,default=Path('./results/generated_noise'))
    p.add_argument('--sigmas',type=float,nargs='+',default=[0,.8])
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seed-threshold',type=float,default=.85)
    p.add_argument('--cross-label-weight',type=float,default=.1)
    p.add_argument('--lambdas',type=float,nargs='+',default=[.1,.3,.5, 1.])
    p.add_argument('--ppr-alpha',type=float,default=.1)
    args=p.parse_args()
    if args.self_test: self_test()
    else: main(args)
