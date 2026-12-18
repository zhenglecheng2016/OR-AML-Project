"""Draw Figure EC.7 from its seven-market values JSON, without a workbook.

Run from the new_demo directory:
python ./src/plotting/plot_figure_ec7.py --input ./data/figure_ec7/baseline_fig_by_split.json --output ./results/generated_figure_ec7/baseline_comparison_by_split.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import numpy as np


EXPECTED_MARKETS = [
    'US bank', 'Germany Bank', 'France Bank', 'Italy Bank',
    'Spain Bank', 'China Bank', 'Rest_countries',
]
EXPECTED_METRICS = ['AUCROC', 'AUPRC', 'TypeI', 'TypeII']
G20 = ['LR', 'SVM', 'RF', 'MLP', 'Ours']
G10 = ['Fed. MLP', 'Fed. GCN', 'ARC', 'CARE', 'Ours (10%)']


def load_values(path):
    with path.open(encoding='utf-8') as stream:
        source = json.load(stream)
    if source.get('markets') != EXPECTED_MARKETS:
        raise ValueError('Market order differs from the seven-market benchmark')
    if source.get('metrics') != EXPECTED_METRICS:
        raise ValueError('Expected AUCROC, AUPRC, TypeI, TypeII in this order')
    if source.get('trained_on_20_percent') != G20 or source.get('trained_on_10_percent') != G10:
        raise ValueError('Training-split group labels differ from Figure EC.7')
    if set(source.get('values', {})) != set(G20 + G10):
        raise ValueError('Figure EC.7 needs exactly ten method series')

    values = {}
    for method in G20 + G10:
        matrix = np.asarray(source['values'][method], dtype=float)
        if matrix.shape != (7, 4) or not np.isfinite(matrix).all():
            raise ValueError(f'{method}: expected finite 7 x 4 values')
        if np.any((matrix < 0) | (matrix > 1)):
            raise ValueError(f'{method}: metrics must lie in [0, 1]')
        if 'mean' in source:
            saved_mean = np.asarray(source['mean'][method], dtype=float)
            if saved_mean.shape != (4,) or not np.allclose(
                    saved_mean, matrix.mean(axis=0), atol=1e-12, rtol=0):
                raise ValueError(f'{method}: saved mean disagrees with market values')
        values[method] = matrix
    return values


def draw(values, output):
    order = G20 + G10
    gap = 0.9
    xs = {method: index for index, method in enumerate(G20)}
    xs.update({method: len(G20) + gap + index for index, method in enumerate(G10)})
    means = {method: values[method].mean(axis=0) for method in order}
    blue, orange, ink, muted, grid = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
    plt.rcParams.update({
        'font.size': 9, 'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#999999', 'axes.linewidth': 0.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.3))
    titles = ['AUCROC', 'AUPRC', 'Type I error at threshold 0.5',
              'Type II error at threshold 0.5']
    offsets = np.linspace(-0.30, 0.30, len(EXPECTED_MARKETS))
    labels = {'Fed. MLP': 'Fed.\nMLP', 'Fed. GCN': 'Fed.\nGCN', 'Ours (10%)': 'Ours'}
    for metric_index, ax in enumerate(axes.ravel()):
        for method in order:
            x = xs[method]
            color = orange if method.startswith('Ours') else blue
            ax.scatter(x + offsets, values[method][:, metric_index], s=22,
                       color=color, edgecolor='white', linewidth=0.6, zorder=3)
            ax.plot([x - 0.38, x + 0.38], [means[method][metric_index]] * 2,
                    color=ink, linewidth=1.6, zorder=4, solid_capstyle='butt')
            top = max(values[method][:, metric_index].max(), means[method][metric_index])
            ax.annotate(f'{means[method][metric_index]:.3f}', (x, top),
                        xytext=(0, 5), textcoords='offset points', ha='center',
                        va='bottom', fontsize=7.5, color=ink)
        ax.set_xticks([xs[method] for method in order])
        ax.set_xticklabels([labels.get(method, method) for method in order],
                           fontsize=8.5, color=ink)
        ax.set_title(titles[metric_index], fontsize=10, color=ink, loc='left', pad=6)
        ax.yaxis.grid(True, color=grid, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis='both', length=0, colors=muted)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.09 * (hi - lo))
        ax.set_xlim(-0.6, xs[G10[-1]] + 0.6)
        transform = blended_transform_factory(ax.transData, ax.transAxes)
        for group, text in ((G20, '20% of the edges for training'),
                            (G10, '10% for training (earlier runs)')):
            x0, x1 = xs[group[0]] - 0.42, xs[group[-1]] + 0.42
            ax.plot([x0, x1], [-0.165, -0.165], transform=transform,
                    color='#999999', linewidth=0.8, clip_on=False)
            ax.text((x0 + x1) / 2, -0.185, text, transform=transform,
                    ha='center', va='top', fontsize=8.5, color=ink)
        ax.axvline(len(G20) - 1 + (1 + gap) / 2, color=grid, linewidth=0.9, zorder=1)
    handles = [
        Line2D([], [], marker='o', linestyle='', color=blue, markeredgecolor='white',
               markersize=6, label='Baseline, one point per market'),
        Line2D([], [], marker='o', linestyle='', color=orange, markeredgecolor='white',
               markersize=6, label='Our method, one point per market'),
        Line2D([], [], color=ink, linewidth=1.6,
               label='Mean over the seven markets (value printed)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.004))
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.4, w_pad=1.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f'Saved {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=Path('./data/figure_ec7/baseline_fig_by_split.json'))
    parser.add_argument('--output', type=Path,
                        default=Path('./results/generated_figure_ec7/baseline_comparison_by_split.png'))
    args = parser.parse_args()
    draw(load_values(args.input), args.output)


if __name__ == '__main__':
    main()
