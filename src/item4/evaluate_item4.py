"""Extend a frozen budget-matched discovery table without changing its cohort.

Use a common accurate solver for singleton-maximum and joint PPR, preserving the
original cohorts, budgets, and paired bootstrap. Separately reproduce historical
results to audit their numerical residue. Requires NumPy, SciPy, pandas; no GPU.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

LEGACY = ['vanilla', 'weighted', 'seeds_only', 'full', 'no_diffusion']
PPR = LEGACY[:4]
METHODS = LEGACY + [m + '_joint' for m in PPR] + ['no_diffusion_local']
CONTRASTS = [(m + '_joint', m) for m in PPR] + [('no_diffusion', 'no_diffusion_local')]


def sha(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def safe_file(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f'Input path escapes its directory: {name}')
    return path


def account_labels(edges, labels, n):
    y = np.zeros(n, bool)
    y[np.unique(edges[labels == 1])] = True
    return y


def incident_scores(edges, scores, n):
    src, dst = edges.T
    not_self = src != dst
    endpoints = np.r_[src, dst[not_self]]
    count = np.bincount(endpoints, minlength=n)
    total = np.bincount(endpoints, weights=np.r_[scores, scores[not_self]], minlength=n)
    return np.divide(total, count, out=np.zeros(n), where=count > 0)


def transition(edges, weights, n):
    degree = np.bincount(edges[:, 0], weights=weights, minlength=n)
    values = np.divide(weights, degree[edges[:, 0]], out=np.zeros(len(edges)),
                       where=degree[edges[:, 0]] > 0)
    qt = sparse.csr_matrix((values, (edges[:, 1], edges[:, 0])), shape=(n, n))
    return qt, degree == 0


def joint_ppr(edges, edge_scores, seeds, lam, a, tolerance=1e-12, max_iter=2000):
    """One uniform restart over Q; dangling mass returns to this SAME vector.

    Same fixed-point equation as Section 6.3.5, solved by sparse power iteration.
    Starting at v leaves unreachable nodes exactly zero. We never average
    normalized singleton PPRs: that is generally wrong with restart-dependent
    dangling redistribution. No seeds -> abstain, as in the reference evaluator.
    """
    n = len(seeds)
    if not 0 < a < 1 or not 0 <= lam <= 1:
        raise ValueError('Require 0<a<1 and 0<=lambda<=1')
    if not np.any(seeds):
        return np.zeros(n), dict(iterations=0, residual_l1=0., mass=0., seed_count=0)
    qt, dangling = transition(edges, (1 - lam) + lam * edge_scores, n)
    v = seeds.astype(float) / seeds.sum()
    r = v.copy()
    for iteration in range(1, max_iter + 1):
        updated = (1 - a) * (qt @ r + r[dangling].sum() * v) + a * v
        error = float(np.abs(updated - r).sum())
        r = updated
        if error < tolerance:
            break
    else:
        raise RuntimeError('Joint PPR did not converge')
    r /= r.sum()
    residual = float(np.abs((1 - a) * (qt @ r + r[dangling].sum() * v) + a * v - r).sum())
    if residual > 1e-10 or np.any(r < 0) or not np.isfinite(r).all():
        raise RuntimeError(f'Invalid joint PPR: residual={residual}')
    return r, dict(iterations=iteration, residual_l1=residual, mass=float(r.sum()), seed_count=int(seeds.sum()))


def consistent_ppr_pair(edges, edge_scores, seeds, lam, a, batch_size=16):
    """Compute accurate singleton-maximum and joint PPR with one factorization.

    Each column x solves (I-(1-a)P.T)x=e_seed. Normalize columns individually
    for singleton PPR; normalize their SUM once for uniform joint restart.
    This is the same linear-system construction used in Section 6.3.5.
    """
    n = len(seeds); ids = np.flatnonzero(seeds)
    if not len(ids):
        return np.zeros(n), np.zeros(n), dict(iterations=0, residual_l1=0., singleton_residual_max=0., mass=0., seed_count=0)
    qt, dangling = transition(edges, (1-lam) + lam*edge_scores, n)
    factor = splu(sparse.eye(n, format='csc') - (1-a)*qt.tocsc())
    maximum, total, worst = np.zeros(n), np.zeros(n), 0.
    for start in range(0, len(ids), batch_size):
        group = ids[start:start+batch_size]
        rhs = np.zeros((n, len(group))); rhs[group, np.arange(len(group))] = 1.
        x = factor.solve(rhs)
        if x.min() < -1e-12 or not np.isfinite(x).all():
            raise RuntimeError('Invalid linear PPR response')
        x = np.maximum(x, 0.)
        single = x / x.sum(axis=0)
        residual = np.abs((1-a)*(qt@single + rhs*single[dangling].sum(axis=0)) + a*rhs - single).sum(axis=0)
        worst = max(worst, float(residual.max()))
        maximum = np.maximum(maximum, single.max(axis=1)); total += x.sum(axis=1)
    joint = total/total.sum(); v = seeds.astype(float)/len(ids)
    residual = float(np.abs((1-a)*(qt@joint + joint[dangling].sum()*v) + a*v-joint).sum())
    if max(worst, residual) > 1e-10:
        raise RuntimeError('Accurate PPR residual exceeds tolerance')
    return maximum, joint, dict(iterations=0, residual_l1=residual, singleton_residual_max=worst,
                               mass=float(joint.sum()), seed_count=len(ids))


def support_diagnostics(name, method, old, accurate, joint, data, budgets):
    """Document where positive initialization residue filled historical budgets."""
    edges = data['edges']; n = len(joint); seeds = data['seeds']
    adjacency = sparse.csr_matrix((np.ones(len(edges)), (edges[:, 1], edges[:, 0])), shape=(n, n))
    reachable = seeds.copy()
    while True:
        extended = reachable | (adjacency@reachable > 0)
        if np.array_equal(extended, reachable): break
        reachable = extended
    eligible = data['eligible']; outside = eligible & ~reachable
    if np.any(accurate[outside] != 0) or np.any(joint[outside] != 0):
        raise RuntimeError('Accurate PPR assigns mass outside directed seed reachability')
    order = np.flatnonzero(eligible & (old > 0)); order = order[np.lexsort((order, -old[order]))]
    return [dict(Market=name, Variant=method, budget=k,
                 reachable_candidates=int((eligible & reachable).sum()),
                 historical_positive_unreachable=int((outside & (old > 0)).sum()),
                 historical_max_unreachable_score=float(old[outside].max(initial=0)),
                 historical_unreachable_selected=int((~reachable[order[:k]]).sum()),
                 accurate_positive_candidates=int((eligible & (accurate > 0)).sum())) for k in budgets]


def seeds_for(method, data):
    base = method.removesuffix('_joint')
    return data['local_seeds'] if base in ('vanilla', 'weighted', 'no_diffusion_local') else data['cross_seeds']


def budget_rows(market, scores, data, budgets):
    y, eligible, known = data['truth'], data['eligible'], data['known']
    rows = []
    for method in METHODS:
        seeds = seeds_for(method, data)
        ids = np.flatnonzero(eligible & (scores[method] > 0))
        order = ids[np.lexsort((ids, -scores[method][ids]))]
        for k in budgets:
            selected = np.zeros(len(y), bool); selected[order[:k]] = True
            hit = selected & y; new = hit & ~seeds; novel = hit & ~known
            denom = int((y & ~seeds).sum()); novel_denom = int((y & ~known).sum())
            flagged, tp, eligible_positive = int(selected.sum()), int(hit.sum()), int(y[eligible].sum())
            ratio = tp / flagged if flagged else np.nan
            rows.append(dict(Market=market, Variant=method, budget=k,
                candidate_accounts=int(eligible.sum()), budget_filled=len(order) >= k,
                eligible_malicious=eligible_positive, flagged=flagged, malicious=tp, ratio=ratio,
                supplied_seed_malicious=int((hit & seeds).sum()), newly_recovered=int(new.sum()),
                nonseed_malicious_total=denom, nonseed_recall=int(new.sum()) / denom if denom else np.nan,
                unknown_recovered=int(novel.sum()), unknown_malicious_total=novel_denom,
                unknown_recall=int(novel.sum()) / novel_denom if novel_denom else np.nan,
                precision_at_k=ratio, recall_at_k=tp / eligible_positive if eligible_positive else np.nan))
    return rows


def bootstrap(scores, y, eligible, budgets, draws, rng, methods=METHODS):
    """Original n-out-of-n account bootstrap, same RNG calls and multiplicities.

    An equivalent prefix-sum implementation avoids allocating N selected-copy
    counts for every budget. Ties use node index; zero scores remain excluded.
    """
    ids = np.flatnonzero(eligible); n = len(ids)
    counts = np.zeros((draws, len(methods), len(budgets), 3))
    if not n:
        return counts
    orders = {}
    for method in methods:
        order = np.lexsort((ids, -scores[method][ids]))
        orders[method] = order[scores[method][ids[order]] > 0]
    for draw in range(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        denominator = float(weights @ y[ids])
        for mi, method in enumerate(methods):
            order = orders[method]
            cumulative = np.r_[0, np.cumsum(weights[order])]
            hit_prefix = np.r_[0, np.cumsum(weights[order] * y[ids[order]])]
            for ki, k in enumerate(budgets):
                taken = min(k, int(cumulative[-1]))
                if taken == cumulative[-1]:
                    hits = hit_prefix[-1]
                else:
                    stop = np.searchsorted(cumulative, taken, side='right') - 1
                    hits = hit_prefix[stop] + (taken - cumulative[stop]) * y[ids[order[stop]]]
                counts[draw, mi, ki] = taken, hits, denominator
    return counts


def ci_rows(counts, market, budgets):
    pairs = [(LEGACY[j], LEGACY[i]) for i, j in itertools.combinations(range(len(LEGACY)), 2)] + CONTRASTS
    rows = []
    for ki, k in enumerate(budgets):
        tp = counts[:, :, ki, 1]
        for metric, denominator in [('precision', counts[:, :, ki, 0]), ('recall', counts[:, :, ki, 2])]:
            value = np.divide(tp, denominator, out=np.full_like(tp, np.nan), where=denominator > 0)
            for newer, older in pairs:
                diff = value[:, METHODS.index(newer)] - value[:, METHODS.index(older)]
                valid = diff[np.isfinite(diff)]
                lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
                rows.append(dict(Market=market, budget=k, metric=metric, comparison=f'{newer} minus {older}',
                                 ci_low=lo, ci_high=hi, valid_draws=len(valid)))
    return rows


def assert_frame_matches(actual, expected, keys, columns, description):
    a, b = actual.set_index(keys), expected.set_index(keys)
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index):
        raise ValueError(f'{description}: row identifiers differ')
    try:
        np.testing.assert_allclose(a.loc[b.index, columns].to_numpy(float), b[columns].to_numpy(float),
                                   atol=1e-12, rtol=0, equal_nan=True)
    except AssertionError as exc:
        raise ValueError(f'{description}: historical results changed') from exc


def load_inputs(args):
    reference, cache = args.reference.resolve(), args.score_cache.resolve()
    meta_path, manifest_path = reference / 'metadata.json', cache / 'cache_manifest.json'
    meta, manifest = (json.loads(p.read_text(encoding='utf-8-sig')) for p in (meta_path, manifest_path))
    if manifest['checkpoint_sha256'] != meta['checkpoint_sha256']:
        raise ValueError('Checkpoint mismatch: use the frozen detector cache behind the existing discovery table, not the updated RF cache')
    config = meta['arguments']
    if config['bootstrap'] != 2000 or config['budgets'] != [500, 1000, 1500, 2000]:
        raise ValueError('Reference is not the requested 2000-draw, 500/1000/1500/2000 experiment')
    if config['label_weight'] != .1:
        raise ValueError('Expected reference cross-bank evidence weight omega=0.1')
    run_meta_path = reference / 'experiment_B_run_metadata.json'
    run_meta = json.loads(run_meta_path.read_text(encoding='utf-8-sig'))
    # The original evaluator enumerated GRAPH_NAMES in this fixed order. It is
    # part of the RNG key SeedSequence([seed, market_index]), not a cosmetic sort.
    names = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
    records = {r['market']: r for r in manifest['records']}
    if set(records) != set(names) or len(manifest['records']) != len(names):
        raise ValueError('Require exactly the seven original markets')
    if run_meta['checkpoint_sha256'] != meta['checkpoint_sha256']:
        raise ValueError('Reference checkpoint metadata disagrees')
    markets, hashes = {}, {str(p): sha(p) for p in (meta_path, manifest_path, run_meta_path)}
    for name in names:
        record = records[name]
        path = safe_file(cache, record['cache'])
        if sha(path) != record['cache_sha256']:
            raise ValueError(f'Prediction cache hash mismatch: {name}')
        hashes[str(path)] = record['cache_sha256']
        account_path = reference / (name.replace(' ', '_') + '_account_scores.npz')
        hashes[str(account_path)] = sha(account_path)
        with np.load(path, allow_pickle=False) as raw:
            data = {k: raw[k] for k in ('accounts', 'edges', 'labels', 'train_idx', 'val_idx', 'test_idx', 'federated')}
        with np.load(account_path, allow_pickle=False) as raw:
            saved = {k: raw[k] for k in raw.files}
        n = len(data['accounts']); edges = data['edges']; labels = data['labels']; train = data['train_idx']
        if len(set(data['accounts'])) != n or edges.shape != (len(labels), 2) or edges.dtype.kind not in 'iu':
            raise ValueError(f'{name}: invalid account IDs or graph shape')
        if np.any(edges < 0) or np.any(edges >= n) or not np.isin(labels, [0, 1]).all():
            raise ValueError(f'{name}: invalid labels/endpoints')
        parts = [data[k] for k in ('train_idx', 'val_idx', 'test_idx')]
        if any(p.dtype.kind not in 'iu' or p.ndim != 1 or np.any(p < 0) or np.any(p >= len(labels)) for p in parts):
            raise ValueError(f'{name}: invalid split indices')
        joined = np.concatenate(parts)
        if len(joined) != len(labels) or len(np.unique(joined)) != len(labels):
            raise ValueError(f'{name}: splits must partition edges')
        split_hash = hashlib.sha256(b''.join(p.tobytes() for p in parts)).hexdigest()
        if split_hash != record['split_sha256']:
            raise ValueError(f'{name}: split hash mismatch')
        for key in ('truth', 'known', 'eligible', 'local_seeds', 'cross_seeds'):
            if saved[key].shape != (n,) or saved[key].dtype != bool:
                raise ValueError(f'{name}: invalid saved mask {key}')
        for key in LEGACY:
            if saved[key].shape != (n,) or not np.isfinite(saved[key]).all() or np.any(saved[key] < 0):
                raise ValueError(f'{name}: invalid saved score {key}')
        pred = np.asarray(data['federated'], dtype=float).copy()
        if pred.shape != labels.shape or not np.isfinite(pred).all() or np.any((pred < 0) | (pred > 1)):
            raise ValueError(f'{name}: invalid detector probabilities')
        pred[train] = labels[train]  # Preserve the original training-label override.
        local = incident_scores(edges, pred, n)
        training_positive = account_labels(edges[train], labels[train], n)
        if not np.array_equal(account_labels(edges, labels, n), saved['truth']):
            raise ValueError(f'{name}: truth/row alignment differs from reference')
        markets[name] = dict(data=data, saved=saved, pred=pred, local=local,
                             training_positive=training_positive,
                             known_ids=set(data['accounts'][training_positive]))
    for name, item in markets.items():
        data, saved = item['data'], item['saved']
        shared_ids = set().union(*(m['known_ids'] for other, m in markets.items() if other != name))
        # Original helper uses float32 labels, matching the evidence arithmetic.
        shared = np.array([account in shared_ids for account in data['accounts']], dtype=np.float32)
        cross = np.clip((1 - config['label_weight']) * item['local'] + config['label_weight'] * shared, 0, 1)
        local_seeds, cross_seeds = item['local'] > config['threshold'], cross > config['threshold']
        union = local_seeds | cross_seeds
        for key, value in dict(local_seeds=local_seeds, cross_seeds=cross_seeds, eligible=~union,
                               known=item['training_positive'] | (shared > 0) | union).items():
            if not np.array_equal(saved[key], value):
                raise ValueError(f'{name}: reconstructed {key} differs from reference')
        if not np.allclose(cross, saved['no_diffusion'], atol=1e-12, rtol=0):
            raise ValueError(f'{name}: cross-bank evidence differs from reference')
    for filename in ('budget_results.csv', 'paired_budget_differences.csv'):
        hashes[str(reference / filename)] = sha(reference / filename)
    return meta, markets, hashes


def aggregate(rows):
    frame = pd.DataFrame(rows)
    sums = ['flagged', 'malicious', 'supplied_seed_malicious', 'newly_recovered', 'nonseed_malicious_total',
            'unknown_recovered', 'unknown_malicious_total', 'eligible_malicious', 'candidate_accounts']
    overall = frame.groupby(['Variant', 'budget'])[sums].sum().reset_index()
    overall['Market'] = 'Overall'
    overall['budget_filled'] = frame.groupby(['Variant', 'budget']).budget_filled.all().to_numpy()
    overall['ratio'] = overall.malicious / overall.flagged.replace(0, np.nan)
    overall['precision_at_k'] = overall.ratio
    overall['recall_at_k'] = overall.malicious / overall.eligible_malicious.replace(0, np.nan)
    overall['nonseed_recall'] = overall.newly_recovered / overall.nonseed_malicious_total.replace(0, np.nan)
    overall['unknown_recall'] = overall.unknown_recovered / overall.unknown_malicious_total.replace(0, np.nan)
    return pd.concat([frame, overall], ignore_index=True)


def main(args):
    meta, markets, hashes = load_inputs(args)
    config = meta['arguments']; budgets = config['budgets']; draws = config['bootstrap']; seed = config['seed']
    print(f"Verified seven reference cohorts; checkpoint {meta['checkpoint_sha256']}; budgets {budgets}; draws {draws}", flush=True)
    if args.validate_only:
        print('Validation only: seed sets, evidence, graph alignment and candidate masks match. No diffusion/bootstrap run.')
        return
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    rows, intervals, checks, total_boot = [], [], [], None
    historical_rows, historical_intervals, historical_total = [], [], None
    numerical_diagnostics = []
    for gi, (name, item) in enumerate(markets.items()):
        saved, data = item['saved'], item['data']
        scores = {m: saved[m].copy() for m in LEGACY}
        scores['no_diffusion_local'] = item['local'].copy()
        for method in PPR:
            joint = method + '_joint'
            lam = config['edge_weight'] if method in ('weighted', 'full') else 0.
            if args.ppr_mode == 'consistent':
                scores[method], scores[joint], check = consistent_ppr_pair(
                    data['edges'], item['pred'], seeds_for(method, saved), lam, config['a'])
                numerical_diagnostics.extend(support_diagnostics(name, method, saved[method], scores[method], scores[joint],
                    dict(edges=data['edges'], seeds=seeds_for(method, saved), eligible=saved['eligible']), budgets))
            else:
                scores[joint], check = joint_ppr(data['edges'], item['pred'], seeds_for(method, saved), lam, config['a'])
            checks.append(dict(Market=name, Variant=joint, edge_weight=lam, **check))
        rows.extend(budget_rows(name, scores, saved, budgets))
        historical_scores = dict(scores, **{m: saved[m] for m in LEGACY})
        historical_rows.extend(budget_rows(name, historical_scores, saved, budgets))
        safe = name.replace(' ', '_')
        np.savez_compressed(output / f'{safe}_account_scores.npz',
            **{k: saved[k] for k in ('truth', 'known', 'eligible', 'local_seeds', 'cross_seeds')}, **scores)
        print(f'{name}: four joint PPRs complete; bootstrapping...', flush=True)
        boot = bootstrap(scores, saved['truth'], saved['eligible'], budgets, draws,
                         np.random.default_rng(np.random.SeedSequence([seed, gi])))
        np.savez_compressed(output / f'{safe}_bootstrap_counts.npz', counts=boot,
                            methods=np.array(METHODS), budgets=np.array(budgets),
                            components=np.array(['flagged', 'true_positive', 'eligible_positive']))
        total_boot = boot.copy() if total_boot is None else total_boot + boot
        intervals.extend(ci_rows(boot, name, budgets))
        historical_boot = boot.copy()
        if args.ppr_mode == 'consistent':
            historical_boot[:, :len(LEGACY)] = bootstrap(historical_scores, saved['truth'], saved['eligible'], budgets, draws,
                np.random.default_rng(np.random.SeedSequence([seed, gi])), methods=LEGACY)
        historical_total = historical_boot.copy() if historical_total is None else historical_total + historical_boot
        historical_intervals.extend(ci_rows(historical_boot, name, budgets))
        print(f'{name}: completed', flush=True)
    intervals.extend(ci_rows(total_boot, 'Overall', budgets))
    historical_intervals.extend(ci_rows(historical_total, 'Overall', budgets))
    np.savez_compressed(output / 'Overall_bootstrap_counts.npz', counts=total_boot,
                        methods=np.array(METHODS), budgets=np.array(budgets),
                        components=np.array(['flagged', 'true_positive', 'eligible_positive']))
    point = aggregate(rows); paired = pd.DataFrame(intervals)
    historical_point = aggregate(historical_rows); historical_paired = pd.DataFrame(historical_intervals)
    lookup = point.set_index(['Market', 'budget', 'Variant'])
    def difference(row):
        newer, older = row.comparison.split(' minus ')
        return lookup.loc[(row.Market, row.budget, newer), row.metric + '_at_k'] - lookup.loc[(row.Market, row.budget, older), row.metric + '_at_k']
    paired['difference'] = paired.apply(difference, axis=1)
    original_lookup = lookup
    lookup = historical_point.set_index(['Market', 'budget', 'Variant'])
    historical_paired['difference'] = historical_paired.apply(difference, axis=1)
    lookup = original_lookup
    old_points = pd.read_csv(args.reference / 'budget_results.csv')
    old_paired = pd.read_csv(args.reference / 'paired_budget_differences.csv')
    assert_frame_matches(historical_point[historical_point.Variant.isin(LEGACY)], old_points, ['Market', 'Variant', 'budget'],
                         ['flagged', 'malicious', 'eligible_malicious', 'precision_at_k', 'recall_at_k',
                          'supplied_seed_malicious', 'newly_recovered', 'nonseed_malicious_total',
                          'unknown_recovered', 'unknown_malicious_total', 'nonseed_recall', 'unknown_recall'], 'Legacy point estimates')
    legacy_contrasts = set(old_paired.comparison)
    assert_frame_matches(historical_paired[historical_paired.comparison.isin(legacy_contrasts)], old_paired,
                         ['Market', 'budget', 'metric', 'comparison'],
                         ['ci_low', 'ci_high', 'valid_draws', 'difference'], 'Legacy paired bootstrap')
    point.to_csv(output / 'budget_results.csv', index=False)
    paired.to_csv(output / 'paired_budget_differences.csv', index=False)
    paired[paired.comparison.isin([f'{a} minus {b}' for a, b in CONTRASTS])].to_csv(output / 'item4_paired_differences.csv', index=False)
    pd.DataFrame(checks).to_csv(output / 'joint_convergence_checks.csv', index=False)
    pd.DataFrame(numerical_diagnostics).to_csv(output / 'numerical_support_diagnostics.csv', index=False)
    save_json(output / 'metadata.json', dict(reference_metadata=meta, input_sha256=hashes,
        script_sha256=sha(__file__), methods=METHODS, new_contrasts=CONTRASTS,
        reference_point_and_bootstrap_verification='PASS: reference point estimates and intervals match within 1e-12',
        ppr_mode=args.ppr_mode,
        interpretation=('Maximum and joint PPR use the same linear-system solver; initialization residue is removed from maximum scores.'
                        if args.ppr_mode == 'consistent' else 'Maximum scores include positive residue outside seed reachability; contrasts are not pure restart-aggregation effects.'),
        candidate_rule='Unchanged saved complement of local/cross seed union; positive scores only; ties by node index',
        joint_restart='One uniform restart on entire original seed set per market; raw stationary r; directed graph; dangling mass returned to same restart',
        joint_solver=('Float64 sparse linear solve for both singleton and joint PPR; residual <=1e-10; no-seed methods abstain'
                      if args.ppr_mode == 'consistent' else 'Float64 sparse power iteration; step tolerance 1e-12; residual <=1e-10'),
        evidence='local=mean incident edge probability, self loops once, training-edge scores overridden by labels; cross=0.9*local+0.1*shared_training_positive_label',
        bootstrap=meta['bootstrap'], limitations=meta['limitations'],
        frozen_checkpoint_sha256=meta['checkpoint_sha256'], complete=True))
    print(f'PASS: reference comparisons verified. Mode={args.ppr_mode}. Results: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path('./results/generated_discovery'))
    parser.add_argument('--score-cache', type=Path, default=Path('./results/generated_scores'))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results_full')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--ppr-mode', choices=['consistent', 'legacy-reproduction'], default='consistent',
                        help='Use common accurate solver (default); legacy mode retains numerical residue in historical maximum scores')
    main(parser.parse_args())
