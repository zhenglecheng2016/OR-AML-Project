"""Figure 3 using experiment_B.py B2, or its saved long/wide results CSV.
Run mode reuses the frozen detector and exact run_B2 implementation; no B1 training.
Overall sums per-country unique-account counts (not globally deduplicated).
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COUNTRIES = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank',
             'Spain Bank', 'China Bank', 'Rest_countries']
METHODS = {'crossbank_ppr': 'Cross-bank PPR', 'vcross': r'PPR + $v_{cross}$',
           'weighted': 'PPR + weighted transition matrix', 'vanilla': 'PPR'}
METRICS = {
    'N_accounts_flagged': ('Account', 'Number of Accounts'),
    'N_malicious': ('Anomalies', 'Number of Malicious Accounts'),
    'N_empty_clusters': ('NoAnomalyCluster', 'Number of Clusters Without Any Malicious Accounts'),
    'Malicious_ratio': ('Anomaly_Ratio', 'Ratio of Malicious Accounts'),
    'N_clusters': ('Cluster', 'Number of Clusters'),
}

def read_results(path):
    data = pd.read_csv(path)
    if 'Variant' in data.columns:
        return data
    rows = []
    for _, row in data.iterrows():
        for variant in METHODS:
            values = {metric: row[f'{variant}__{metric}'] for metric in METRICS}
            rows.append(dict(Market=row['Market'], Variant=variant, **values))
    return pd.DataFrame(rows)


def validate(data):
    data = data.copy()
    required = {'Market', 'Variant', *METRICS}
    if not required.issubset(data.columns):
        raise ValueError(f'Missing columns: {required - set(data.columns)}')
    if data.duplicated(['Market', 'Variant']).any():
        raise ValueError('Duplicate country/variant rows')
    if set(zip(data.Market, data.Variant)) != {(c,v) for c in COUNTRIES for v in METHODS}:
        raise ValueError('Expected seven countries and all four variants, without Overall rows')
    for metric in METRICS:
        data[metric] = pd.to_numeric(data[metric], errors='raise')
        if not np.isfinite(data[metric]).all() or (data[metric] < 0).any():
            raise ValueError(f'Invalid {metric}')
        if metric != 'Malicious_ratio' and (data[metric] % 1 != 0).any():
            raise ValueError(f'Noninteger counts in {metric}')
    if (data.N_malicious > data.N_accounts_flagged).any():
        raise ValueError('Malicious count exceeds total account count')
    if (data.N_empty_clusters > data.N_clusters).any():
        raise ValueError('Empty-cluster count exceeds cluster count')
    ratio = data.N_malicious.div(data.N_accounts_flagged.replace(0, np.nan)).fillna(0)
    if not np.allclose(data.Malicious_ratio, ratio, atol=1e-6, rtol=0):
        raise ValueError('Ratios disagree with account counts; use unrounded B2 results')
    return data


def draw(ax, data, metric):
    order = COUNTRIES + ['Overall']
    for i, (variant, label) in enumerate(METHODS.items()):
        values = data[data.Variant.eq(variant)].set_index('Market').loc[order, metric]
        ax.bar(np.arange(8) + .2*(i-1.5), values, width=.2, label=label)
    ax.set_xticks(np.arange(8), ['US Bank', 'Germany Bank', 'France Bank', 'Italy Bank',
                               'Spain Bank', 'China Bank', 'Rest Countries', 'Overall'],
                  rotation=30, ha='right', fontsize=11)
    ax.set_title(METRICS[metric][1], fontsize=12)
    ax.set_ylim(0, 1 if metric == 'Malicious_ratio' else max(1, data[metric].max() * 1.25))
    ax.legend(fontsize=8)


def main(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = args.config.resolve()
    configuration = json.loads(config_path.read_text(encoding='utf-8-sig'))
    if args.csv:
        source_config = args.csv.resolve().parent / 'experiment_B_run_metadata.json'
        actual = json.loads(source_config.read_text(encoding='utf-8-sig'))
        for key in ('cross_label_weight', 'seed_threshold', 'ppr_alpha', 'checkpoint_sha256'):
            if actual[key] != configuration[key]:
                raise ValueError(f'CSV configuration differs from Table 16: {key}')
        data = read_results(args.csv)
        metadata = {'mode': 'saved_csv', 'input': str(args.csv.resolve()),
                    'input_sha256': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                    'configuration': 'Refer to the source run metadata; not inferred from current code.'}
    else:
        project = args.project.resolve()
        dataset = (args.dataset or project / 'dataset/medium scale dataset/large_dataset_no_distribution_shift_fixed_min_max').resolve()
        weights = (args.weights or project / 'model_weights.pth').resolve()
        if not (project / 'experiment_B_new.py').is_file() or not dataset.is_dir() or not weights.is_file():
            raise FileNotFoundError('Check --project, --dataset and --weights paths')
        sys.path.insert(0, str(project))
        previous = Path.cwd()
        try:
            os.chdir(project)
            b = importlib.import_module('experiment_B_new')
            b.OUT_DIR = str(output)
            # b.CROSS_LABEL_WEIGHT = configuration['cross_label_weight']
            b.CROSS_LABEL_WEIGHT = 0.1
            # b.SEED_NODE_THRE = configuration['seed_threshold']
            b.SEED_NODE_THRE = 0.85
            # b.SEED_NODE_THRE = 0.9
            b.PPR_ALPHA = configuration['ppr_alpha']
            b._run_ppr_variant.__defaults__ = (b.SEED_NODE_THRE,)
            b.set_seed(42)
            graphs = [b.Dataset(name, prefix=str(dataset) + os.sep) for name in b.GRAPH_NAMES]
            model = b.load_global_model(graphs, str(weights))
            b.validate_checkpoint(graphs, model, str(dataset), str(weights), b.LOCAL_ROUNDS_B1, None, .02)
            print(f'B2: threshold={b.SEED_NODE_THRE}, shared weight={b.CROSS_LABEL_WEIGHT}, alpha={b.PPR_ALPHA}')
            data = b.run_B2(graphs, model)
            b.build_B2_country_table(data).to_csv(output / 'experiment_B2_by_country-{}.csv'.format(b.SEED_NODE_THRE), index=False)
            metadata = {'mode': 'run_B2', 'seed_threshold': b.SEED_NODE_THRE,
                        'cross_label_weight': b.CROSS_LABEL_WEIGHT, 'ppr_alpha': b.PPR_ALPHA,
                        'source': str(project / 'experiment_B_new.py'),
                        'source_sha256': hashlib.sha256((project / 'experiment_B_new.py').read_bytes()).hexdigest()}
        finally:
            os.chdir(previous)
    metadata['experiment_configuration'] = configuration
    data = validate(data)
    data.to_csv(output / 'experiment_B2_ordering_table.csv', index=False)
    counts = [m for m in METRICS if m != 'Malicious_ratio']
    overall = data.groupby('Variant', sort=False)[counts].sum().reset_index()
    overall['Market'] = 'Overall'
    overall['Malicious_ratio'] = overall.N_malicious.div(overall.N_accounts_flagged.replace(0, np.nan)).fillna(0)
    plot_data = pd.concat([data, overall], ignore_index=True)
    plot_data.to_csv(output / 'figure3_plot_data.csv', index=False)
    metadata['measurement'] = 'Unique accounts within country; Overall sums country counts; ratio of summed counts. Labels from all edges evaluate recovery, not held-out node performance.'
    (output / 'figure3_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    plt.style.use('seaborn-v0_8-colorblind')
    for metric, (filename, _) in METRICS.items():
        fig, ax = plt.subplots(figsize=(10, 5))
        draw(ax, plot_data, metric)
        fig.tight_layout()
        fig.savefig(output / f'{filename}.png', dpi=500)
        print(f'Saved {filename}.png ({metric})')
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for letter, ax, metric in zip('abcd', axes.flat, list(METRICS)[:4]):
        draw(ax, plot_data, metric)
        ax.set_title(f'({letter}) {METRICS[metric][1]}', fontsize=12)
    fig.tight_layout()
    fig.savefig(output / 'Figure3.png', dpi=300)
    fig.savefig(output / 'Figure3.pdf')
    plt.close(fig)
    print(overall.to_string(index=False))
    print(f'Saved Figure 3 to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true', help='Run B2 only using the existing checkpoint')
    mode.add_argument('--csv', type=Path, help='Plot existing B2 long or by-country CSV')
    parser.add_argument('--project', type=Path, default=Path('./src'))
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path, default=Path('./results/generated_figure_ec2'))
    parser.add_argument('--config', type=Path, default=Path('./results/reruns_corrected/discovery/experiment_B_run_metadata.json'))
    main(parser.parse_args())

