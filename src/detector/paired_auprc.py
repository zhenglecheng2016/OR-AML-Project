"""Paired, market-stratified test-edge bootstrap for local/federated AP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def verified_manifest(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'cache_manifest.json').read_text(encoding='utf-8-sig'))
    if manifest.get('complete') is False:
        raise ValueError('Prediction export is incomplete')
    records = manifest['records']
    if not records or len({r['market'] for r in records}) != len(records):
        raise ValueError('Manifest must contain unique, nonempty markets')
    paths = []
    for record in records:
        path = (directory / record['cache']).resolve()
        if not path.is_relative_to(directory) or path in paths:
            raise ValueError('Unsafe or repeated cache path')
        if sha256(path) != record['cache_sha256']:
            raise ValueError(f'Cache hash mismatch: {path}')
        paths.append(path)
    return manifest, paths


def validate_arrays(data, require_local=True):
    labels = np.asarray(data['labels'])
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError('Labels must be a one-dimensional binary array')
    n = len(labels)
    splits = []
    for key in ('train_idx', 'val_idx', 'test_idx'):
        index = np.asarray(data[key])
        if index.ndim != 1 or index.dtype.kind not in 'iu':
            raise ValueError(f'{key} must contain integer indices')
        if np.any(index < 0) or np.any(index >= n) or len(np.unique(index)) != len(index):
            raise ValueError(f'{key} contains repeated or invalid indices')
        splits.append(index)
    all_indices = np.concatenate(splits)
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError('Train, validation, and test splits overlap')
    test = splits[-1]
    if len(test) == 0 or len(np.unique(labels[test])) != 2:
        raise ValueError('Each original test set must contain both classes')
    for key in ('federated', 'local') if require_local else ('federated',):
        if key not in data:
            raise ValueError(f'Missing {key} predictions; export both detectors first')
        score = np.asarray(data[key])
        if score.shape != labels.shape or not np.isfinite(score).all():
            raise ValueError(f'{key} must contain one finite score per edge')
    return test


class AveragePrecision:
    """Exact non-interpolated AP, with ties grouped before computing precision.

    Sorting once makes repeated integer-weight bootstrap evaluation inexpensive.
    A resample with no positives has AP=0, matching sklearn; it is counted, not
    discarded or redrawn (which would change the resampling distribution).
    """
    def __init__(self, labels, scores):
        labels, scores = np.asarray(labels), np.asarray(scores)
        self.order = np.argsort(-scores, kind='stable')
        ordered = scores[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.labels = labels[self.order].astype(float)
        self.n = len(labels)

    def __call__(self, weights=None):
        weights = np.ones(self.n) if weights is None else np.asarray(weights)[self.order]
        total = np.add.reduceat(weights, self.starts)
        positive = np.add.reduceat(weights * self.labels, self.starts)
        cumulative_total = np.cumsum(total)
        cumulative_positive = np.cumsum(positive)
        if cumulative_positive[-1] == 0:
            return 0.0
        precision = np.divide(cumulative_positive, cumulative_total,
                              out=np.zeros_like(cumulative_positive), where=cumulative_total > 0)
        return float(np.dot(positive, precision) / cumulative_positive[-1])


def compare(markets, draws=2000, seed=42, progress=False):
    """markets: ordered list of (name, binary labels, local scores, fed scores)."""
    if draws < 2 or seed < 0 or not markets:
        raise ValueError('Need at least two draws, a nonnegative seed, and markets')
    rng = np.random.default_rng(seed)
    evaluators = [(AveragePrecision(y, local), AveragePrecision(y, fed))
                  for _, y, local, fed in markets]
    pooled_labels = np.concatenate([m[1] for m in markets])
    pooled = [AveragePrecision(pooled_labels, np.concatenate([m[j] for m in markets]))
              for j in (2, 3)]
    count = len(markets)
    point = np.empty((count + 2, 3))
    point[:count, :2] = [[local(), fed()] for local, fed in evaluators]
    point[count, :2] = point[:count, :2].mean(axis=0)
    point[count + 1, :2] = [fn() for fn in pooled]
    point[:, 2] = point[:, 1] - point[:, 0]
    samples = np.empty((draws, count + 2, 3))
    zero_positive = np.zeros(count + 1, dtype=int)
    for draw in range(draws):
        weights = []
        for i, ((_, labels, _, _), (local, fed)) in enumerate(zip(markets, evaluators)):
            n = len(labels)
            w = np.bincount(rng.integers(n, size=n), minlength=n)
            weights.append(w)
            zero_positive[i] += np.dot(w, labels) == 0
            samples[draw, i, :2] = local(w), fed(w)
        samples[draw, count, :2] = samples[draw, :count, :2].mean(axis=0)
        pooled_weights = np.concatenate(weights)
        zero_positive[-1] += np.dot(pooled_weights, pooled_labels) == 0
        samples[draw, count + 1, :2] = [fn(pooled_weights) for fn in pooled]
        samples[draw, :, 2] = samples[draw, :, 1] - samples[draw, :, 0]
        if progress and (draw + 1) % 100 == 0:
            print(f'Bootstrap {draw + 1}/{draws}', flush=True)
    intervals = np.quantile(samples, [0.025, 0.975], axis=0, method='linear')
    rows = []
    names = [m[0] for m in markets] + ['Overall (macro)', 'Overall (pooled)']
    for i, name in enumerate(names):
        labels = markets[i][1] if i < count else pooled_labels
        row = dict(market=name, n_test=len(labels), n_positive=int(labels.sum()))
        for j, metric in enumerate(('local_ap', 'federated_ap', 'delta_ap')):
            row[metric] = float(point[i, j])
            row[metric + '_low'] = float(intervals[0, i, j])
            row[metric + '_high'] = float(intervals[1, i, j])
        rows.append(row)
    return rows, samples, zero_positive


def latex_table(rows, draws):
    def escape(text):
        replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
                        '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{',
                        '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
        return ''.join(replacements.get(c, c) for c in text)
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Local versus federated detector average precision (AUPRC). '
             + f'Brackets give 95\\% percentile intervals from {draws:,} paired bootstrap draws '
             + r'over test-edge rows, stratified by market. $\Delta$ is federated minus local. '
             + r'Macro averages markets equally; pooled AP concatenates test predictions.}',
             r'\label{tab:detector-paired-auprc}', r'\begin{tabular}{lrrr}', r'\hline',
             r'Market & Local AP & Federated AP & $\Delta$ AP \\', r'\hline']
    for row in rows:
        cells = [escape(row['market'])]
        for key in ('local_ap', 'federated_ap', 'delta_ap'):
            cells.append(f"{row[key]:.4f} [{row[key + '_low']:.4f}, {row[key + '_high']:.4f}]")
        lines.append(' & '.join(cells) + r' \\')
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table}', ''])
    return '\n'.join(lines)


def main(args):
    if args.draws < 2 or args.seed < 0:
        raise ValueError('Need at least two draws and a nonnegative seed')
    manifest, paths = verified_manifest(args.cache)
    markets = []
    for record, path in zip(manifest['records'], paths):
        with np.load(path, allow_pickle=False) as data:
            test = validate_arrays(data)
            markets.append((record['market'], data['labels'][test].astype(int),
                            data['local'][test], data['federated'][test]))
    args.output.mkdir(parents=True, exist_ok=False)
    rows, samples, zero_positive = compare(markets, args.draws, args.seed, progress=True)
    with (args.output / 'detector_comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'detector_comparison.tex').write_text(latex_table(rows, args.draws), encoding='utf-8')
    np.savez_compressed(args.output / 'bootstrap_draws.npz', values=samples,
                        markets=np.array([r['market'] for r in rows]),
                        metrics=np.array(['local_ap', 'federated_ap', 'delta_ap']))
    save_json(args.output / 'run_manifest.json', dict(
        draws=args.draws, seed=args.seed, numpy_version=np.__version__,
        script_sha256=sha256(__file__), input_manifest=manifest,
        input_manifest_sha256=sha256(args.cache / 'cache_manifest.json'),
        metric='Non-interpolated average precision, matching sklearn.average_precision_score',
        bootstrap='Independent n-out-of-n edge-row sampling within each market; identical '
                  'multiplicities for local and federated; same draws for macro and pooled AP',
        interval='Two-sided 95% percentile, linear quantiles; delta computed inside each draw',
        zero_positive_draws=dict(zip([m[0] for m in markets] + ['Overall (pooled)'],
                                     zero_positive.tolist())),
        limitations='Conditional on fitted detectors and fixed test splits; does not include '
                    'training randomness or account/group/transaction dependence. Repeated '
                    'cross-market observations remain separate market-edge rows. Pooled AP '
                    'assumes detector scores are comparable across markets. Training and '
                    'checkpoint-selection leakage cannot be certified from prediction caches.',
        results=rows))
    print(f'Results saved to {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    main(parser.parse_args())
