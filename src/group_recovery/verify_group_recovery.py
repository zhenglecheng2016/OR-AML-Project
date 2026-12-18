"""Independent saved-output audit, including edge-list power iteration.

Run: python group_recovery/verify_group_recovery.py --results PATH
This writes correctness_checks.json in the selected results directory.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from evaluate_group_recovery import JointPPR, METRICS, load_groups, sha


def direct_iteration(edges, scores, n, lam, seeds, a):
    weights = (1-lam) + lam*scores
    degree = np.bincount(edges[:, 0], weights=weights, minlength=n)
    probabilities = np.divide(weights, degree[edges[:, 0]], out=np.zeros(len(edges)),
                              where=degree[edges[:, 0]] > 0)
    restart = np.zeros(n)
    restart[seeds] = 1/len(seeds)
    rank = restart.copy()
    for iteration in range(2000):
        incoming = np.bincount(edges[:, 1], weights=rank[edges[:, 0]]*probabilities, minlength=n)
        new = (1-a)*(incoming + rank[degree == 0].sum()*restart) + a*restart
        delta = np.abs(new-rank).sum()
        rank = new
        if delta < 5e-15:
            break
    else:
        raise AssertionError("Independent power iteration did not converge")
    return rank, int(np.sum((degree > 0) & (degree < 1e-12)))


def paired_pooling_count(seeds):
    pooling = seeds[seeds.experiment == "pooling"]
    if pooling.empty:
        return 0
    pool = pooling.pivot(index=["market", "group", "k", "subset"], columns="condition", values="excluded")
    assert set(pool.columns) == {"local", "pooled"}
    assert pool.notna().all().all() and pool.local.eq(pool.pooled).all()
    return len(pool)


def direct_tracing_orders(edges, scores, n, lam, seeds, z, candidates):
    """Independent edge-list aggregation, without evaluator sparse matrices."""
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seeds] = True
    orders = {}
    for method, directions in [("tracing_outgoing", [(0, 1)]),
                               ("tracing_both", [(0, 1), (1, 0)])]:
        totals, linked = np.zeros(n), np.zeros(n, dtype=bool)
        for start, end in directions:
            keep = seed_mask[edges[:, start]]
            if start == 1:
                keep &= edges[:, 0] != edges[:, 1]
            endpoints = edges[keep, end]
            np.add.at(totals, endpoints, 1 - lam + lam * scores[keep])
            linked[endpoints] = True
        orders[method] = np.array(sorted(candidates, key=lambda u:
            (not linked[u], -totals[u] if linked[u] else -z[u], u)), dtype=int)
    return orders


def audit_statistics(trials, saved_group_means, summary, differences, arguments):
    """Rebuild all reported statistics from trials, using direct index resampling.

    Does not call the evaluator's group_bootstrap or reuse its count matrices.
    """
    keys = ["market", "group", "experiment", "k", "condition", "lambda", "method"]
    means = trials.groupby(keys)[METRICS].mean().sort_index()
    stored = saved_group_means.set_index(keys)[METRICS].sort_index()
    pd.testing.assert_index_equal(means.index, stored.index)
    np.testing.assert_allclose(means, stored, rtol=0, atol=1e-14)
    base = means.reset_index()
    cells = {}
    for scope in [*base.market.unique(), "Overall"]:
        data = base if scope == "Overall" else base[base.market == scope]
        for (experiment, k), cell in data.groupby(["experiment", "k"]):
            cells[(scope, experiment, k)] = {
                config: frame.set_index(["group", "market"])[METRICS]
                for config, frame in cell.groupby(["condition", "lambda", "method"])}
    index_cache = {}

    def expected_statistics(scope, experiment, k, values):
        values = values.sort_index()
        cohort = tuple(int(g) for g in values.index)
        key = (scope, experiment, int(k), cohort)
        if key not in index_cache:
            # Match the recorded random stream, then sample values directly.
            digest = hashlib.sha256(json.dumps(("bootstrap", *key)).encode()).digest()
            rng = np.random.default_rng(np.random.SeedSequence(
                [arguments["seed"], *np.frombuffer(digest[:16], dtype="<u4").tolist()]))
            index_cache[key] = rng.integers(len(values), size=(arguments["bootstrap"], len(values)))
        draws = values.to_numpy()[index_cache[key]].mean(axis=1)
        return [values.mean(), *np.quantile(draws, [.025, .975])]

    for row in summary.to_dict("records"):
        cell = cells[(row["market"], row["experiment"], row["k"])]
        values = cell[(row["condition"], row["lambda"], row["method"])][row["metric"]].groupby(level="group").mean()
        expected = expected_statistics(row["market"], row["experiment"], row["k"], values)
        np.testing.assert_allclose([row["mean"], row["ci_low"], row["ci_high"]], expected, rtol=0, atol=1e-13)
        assert row["n_groups"] == len(values) and row["valid_draws"] == arguments["bootstrap"]
    for row in differences.to_dict("records"):
        cell = cells[(row["market"], row["experiment"], row["k"])]
        left, right = tuple(json.loads(row["left"])), tuple(json.loads(row["right"]))
        lhs, rhs = cell[left][row["metric"]], cell[right][row["metric"]]
        paired = pd.concat([lhs.rename("left"), rhs.rename("right")], axis=1, join="inner").dropna()
        averages = paired.groupby(level="group").mean()
        expected = expected_statistics(row["market"], row["experiment"], row["k"], averages.right - averages.left)
        np.testing.assert_allclose([row["difference"], row["ci_low"], row["ci_high"]], expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose([row["left_mean"], row["right_mean"]], averages.mean(), rtol=0, atol=1e-13)
        assert row["n_paired_groups"] == len(averages) and row["n_paired_market_groups"] == len(paired)
        assert row["valid_draws"] == arguments["bootstrap"]
    return len(summary) + len(differences)


def audit_tracing_tables(results, trials, means, summary, arguments):
    focused = pd.read_csv(results / "tracing_paired_differences.csv")
    # This independently checks even the reversed contrast CI endpoints.
    audit_statistics(trials, means, summary.iloc[:0], focused, arguments)
    keys = ["market", "experiment", "k", "condition", "lambda", "metric"]
    methods = ["ppr", "tracing_outgoing", "tracing_both"]
    selected = summary[summary.experiment.isin(["known", "pooling"])
        & summary.metric.isin(["precision_at_L", "recall_at_5L"]) & summary.method.isin(methods)]
    expected_contrasts = []
    for row in selected.to_dict("records"):
        if row["method"] == "ppr":
            for method in methods[1:]:
                expected_contrasts.append(tuple(row[key] for key in keys) + (f"ppr_minus_{method}", "ppr"))
        if row["experiment"] == "pooling" and row["condition"] == "pooled":
            expected_contrasts.append(tuple("pooled-minus-local" if key == "condition" else row[key]
                for key in keys) + ("pooled_minus_local", row["method"]))
    observed = list(focused[[*keys, "contrast", "method"]].itertuples(index=False, name=None))
    assert sorted(observed) == sorted(expected_contrasts)
    indexed = selected.set_index([*keys, "method"]).sort_index()
    deltas = focused.set_index([*keys, "contrast", "method"]).sort_index()
    checked = len(focused)
    for experiment, filename in [("known", "known_member_tracing_table.csv"),
                                 ("pooling", "pooling_tracing_table.csv")]:
        table = pd.read_csv(results / filename)
        expected_keys = selected[(selected.experiment == experiment) & (selected.method == "ppr")][keys]
        assert sorted(table[keys].itertuples(index=False, name=None)) == sorted(
            expected_keys.itertuples(index=False, name=None))
        for row in table.to_dict("records"):
            key = tuple(row[k] for k in keys)
            for method in methods:
                source = indexed.loc[(*key, method)]
                for stat in ["mean", "ci_low", "ci_high", "n_groups"]:
                    np.testing.assert_allclose(row[f"{method}_{stat}"], source[stat], rtol=0, atol=1e-13)
            for method in methods[1:]:
                label = f"ppr_minus_{method}"
                source = deltas.loc[(*key, label, "ppr")]
                for stat in ["difference", "ci_low", "ci_high", "n_paired_groups"]:
                    np.testing.assert_allclose(row[f"{label}_{stat}"], source[stat], rtol=0, atol=1e-13)
        checked += len(table)
    return checked


def audit_seeds(metadata, groups, seeds, trials):
    """Check EVERY saved seed support and candidate-budget record against sources."""
    source = metadata["ownership_source"]
    assert sha(source["accounts"]) == source["accounts_sha256"]
    assert sha(source["classification_source"]) == source["classification_sha256"]
    tree = ast.parse(Path(source["classification_source"]).read_text(encoding="utf-8-sig"))
    us_names = set(next(ast.literal_eval(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "us_banks" for t in node.targets)))
    registry = pd.read_csv(source["accounts"], dtype=str).set_index("Account Number")
    data, graphs = {}, {}
    for rec in metadata["input_files"]:
        for file_key, hash_key in [("cache", "cache_sha256"), ("graph", "graph_sha256"), ("saved_seeds", "saved_seeds_sha256")]:
            assert sha(rec[file_key]) == rec[hash_key]
        with np.load(rec["cache"]) as cache, np.load(rec["saved_seeds"]) as saved:
            data[rec["market"]] = (cache["accounts"], cache["edges"], saved["local_seeds"], saved["cross_seeds"])
            graphs[rec["market"]] = set(cache["accounts"])
    seed_key = ["market", "group", "experiment", "k", "subset", "condition"]
    assert not seeds.duplicated(seed_key).any()
    assert not trials.duplicated([*seed_key, "lambda", "method"]).any()
    methods = set(metadata.get("methods", ["evidence", "ppr", "fusion"]))
    assert len(trials) == len(seeds)*len(metadata["arguments"]["lambdas"])*len(methods)
    trial_cells = {key: cell for key, cell in trials.groupby(seed_key)}
    assert set(trial_cells) == set(seeds[seed_key].itertuples(index=False, name=None))
    for market, market_seeds in seeds.groupby("market"):
        accounts, edges, local_mask, shared_mask = data[market]
        bases = registry.loc[accounts, "Bank Name"].str.replace(r"\s*#\d+", "", regex=True).str.strip()
        assert len(bases) == len(accounts)  # No duplicated registry identities in graph.
        named = {"Germany Bank", "France Bank", "Italy Bank", "Spain Bank", "China Bank"}
        owners = np.array(["US bank" if name in us_names or name == "US Bank" else
                           name if name in named else "Rest_countries" for name in bases])
        local_nodes = set(np.flatnonzero(owners == market))
        border_nodes = set()
        for u, v in edges:
            if (u in local_nodes) != (v in local_nodes):
                border_nodes.update((u, v))
        groups_here = {group: {i for i, account in enumerate(accounts) if account in groups[group]}
                       for group in market_seeds.group.unique()}
        paired_local = market_seeds[market_seeds.condition == "local"].set_index(["group", "experiment", "k", "subset"])
        for row in market_seeds.to_dict("records"):
            member_nodes = groups_here[row["group"]]
            support_list, excluded_list = json.loads(row["seeds"]), json.loads(row["excluded"])
            support, excluded = set(support_list), set(excluded_list)
            assert len(support) == len(support_list) and len(excluded) == len(excluded_list)
            assert support <= excluded <= member_nodes
            assert len(member_nodes) >= 6 and len(member_nodes - excluded) >= 2
            if row["experiment"] == "known":
                assert len(support) == row["k"] and support == excluded
            elif row["experiment"] == "deployed":
                mask = local_mask if row["condition"] == "local" else shared_mask
                assert support == member_nodes.intersection(np.flatnonzero(mask)) == excluded
            else:
                local_row = paired_local.loc[(row["group"], "pooling", row["k"], row["subset"])]
                local_support = set(json.loads(local_row.seeds))
                assert len(local_support) == row["k"] and local_support <= local_nodes
                assert len(excluded) == 2*row["k"] and local_support <= excluded
                extra = excluded - local_support
                assert len(extra) == row["k"] and not extra.intersection(local_nodes)
                assert extra <= border_nodes
                assert all(accounts[u] in graphs[owners[u]] for u in extra)
                assert support == (local_support if row["condition"] == "local" else excluded)
            cell = trial_cells[tuple(row[key] for key in seed_key)]
            assert set(cell["lambda"]) == set(metadata["arguments"]["lambdas"])
            assert set(cell.method) == methods
            assert all(set(part.method) == methods for _, part in cell.groupby("lambda"))
            budget = len(member_nodes - excluded)
            for column, value in [("group_size", len(member_nodes)), ("n_seeds", len(support)),
                    ("n_excluded", len(excluded)), ("L", budget), ("candidates", len(accounts) - len(excluded)),
                    ("top_5L_size", min(5*budget, len(accounts) - len(excluded)))]:
                assert cell[column].eq(value).all(), (column, row)
    return len(seeds)


def audit_descriptives(metadata, groups, results):
    size_rows, seed_rows = [], []
    for group, accounts in groups.items():
        size_rows.append(dict(market="Global annotation", group=group, size=len(accounts)))
    for rec in metadata["input_files"]:
        market = rec["market"]
        with np.load(rec["cache"]) as cache, np.load(rec["saved_seeds"]) as saved:
            accounts = cache["accounts"]
            graph_accounts = set(accounts)
            local = set(accounts[saved["local_seeds"]])
            shared = set(accounts[saved["cross_seeds"]])
        for group, members in groups.items():
            present = members & graph_accounts
            size_rows.append(dict(market=market, group=group, size=len(present)))
            for condition, actual in [("local", local), ("shared", shared)]:
                count = len(present & actual)
                remaining = len(present) - count
                if not present:
                    status = "absent"
                elif len(present) < 6:
                    status = "group_below_6"
                elif not count:
                    status = "no_seeds"
                elif remaining < 2:
                    status = "fewer_than_2_remaining"
                else:
                    status = "eligible"
                seed_rows.append(dict(market=market, group=group, condition=condition,
                    group_size=len(present), n_seeds=count, remaining=remaining, recovery_status=status))
    sizes, counts = pd.DataFrame(size_rows), pd.DataFrame(seed_rows)

    def check(frame, filename, keys):
        stored = pd.read_csv(results / filename)
        expected = frame[stored.columns].sort_values(keys).reset_index(drop=True)
        stored = stored.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(stored, expected, check_dtype=False, rtol=0, atol=1e-12)

    check(sizes, "group_sizes.csv", ["market", "group"])
    check(counts, "deployed_seed_counts.csv", ["market", "group", "condition"])
    histogram = counts[counts.group_size > 0].groupby(["market", "condition", "n_seeds"]).size().rename("n_groups").reset_index()
    check(histogram, "deployed_seed_histograms.csv", ["market", "condition", "n_seeds"])
    distribution = sizes.groupby(["market", "size"]).size().rename("n_groups").reset_index()
    check(distribution, "group_size_distribution.csv", ["market", "size"])
    size_summary = sizes[sizes["size"] > 0].groupby("market")["size"].describe(percentiles=[.25, .5, .75, .9]).reset_index()
    check(size_summary, "group_size_summary.csv", ["market"])
    return dict(group_size_rows=len(sizes), deployed_count_rows=len(counts), global_groups=len(groups))


def main(results, samples_per_condition=2, tables_only=False):
    metadata = json.loads((results / "metadata.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["script_sha256"] == sha(Path(__file__).with_name("evaluate_group_recovery.py"))
    arguments = metadata["arguments"]
    assert sha(arguments["patterns"]) == metadata["patterns_sha256"]
    groups = load_groups(arguments["patterns"])
    malicious_accounts = set().union(*groups.values())
    trials = pd.read_csv(results / "trials.csv")
    seeds = pd.read_csv(results / "seed_subsets.csv")
    summary = pd.read_csv(results / "summary.csv")
    differences = pd.read_csv(results / "paired_differences.csv")
    assert summary.valid_draws.eq(arguments["bootstrap"]).all()
    assert differences.valid_draws.eq(arguments["bootstrap"]).all()
    assert trials[METRICS].ge(0).all().all() and trials[METRICS].le(1).all().all()
    assert trials.malicious_precision_at_L.ge(trials.precision_at_L - 1e-15).all()
    for _, cell in trials[trials.experiment == "known"].groupby(["market", "group", "k", "lambda", "method"]):
        assert cell.subset.nunique() == arguments["subsets"]
    pool_count = paired_pooling_count(seeds)
    audited_seeds = audit_seeds(metadata, groups, seeds, trials)
    audited_statistics = audit_statistics(trials, pd.read_csv(results / "group_means.csv"), summary, differences, arguments)
    if "tracing_outgoing" in metadata.get("methods", []):
        audited_statistics += audit_tracing_tables(results, trials, pd.read_csv(results / "group_means.csv"), summary, arguments)
    descriptives = audit_descriptives(metadata, groups, results)
    print(f"Verified all {audited_seeds} seed supports and {audited_statistics} statistical rows", flush=True)
    if tables_only:
        report = dict(status="passed", evaluator_sha256=metadata["script_sha256"], verifier_sha256=sha(__file__),
                      seed_supports_audited=audited_seeds, statistical_rows_independently_recomputed=audited_statistics,
                      descriptive_tables=descriptives, bootstrap_draws=arguments["bootstrap"], smoke_test=metadata["smoke_test"])
        (results / "table_checks.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    maximum_error, checked_metrics, clamp_rows = 0., 0, []
    for record in metadata["input_files"]:
        market = record["market"]
        selected = seeds[seeds.market == market]
        if selected.empty:
            continue
        # Fixed random sample reaches different k/subset settings than head(1).
        selected = pd.concat([cell.sample(n=min(len(cell), samples_per_condition), random_state=734)
                              for _, cell in selected.groupby(["experiment", "condition"], sort=False)])
        with np.load(record["cache"]) as cache:
            edges, accounts = cache["edges"], cache["accounts"]
            scores = cache["federated"].astype(float)
            if arguments["score_mode"] == "train-clamped":
                scores[cache["train_idx"]] = cache["labels"][cache["train_idx"]]
        n = len(accounts)
        # Independent incident aggregation with indexed addition.
        total, count = np.zeros(n), np.zeros(n)
        for endpoint in [0, 1]:
            keep = np.ones(len(edges), bool) if endpoint == 0 else edges[:, 0] != edges[:, 1]
            np.add.at(total, edges[keep, endpoint], scores[keep])
            np.add.at(count, edges[keep, endpoint], 1)
        z = np.divide(total, count, out=np.zeros(n), where=count > 0)
        for lam in arguments["lambdas"]:
            op = JointPPR(edges, scores, n, lam, arguments["a"])
            for _, seed_row in selected.iterrows():
                support = np.array(json.loads(seed_row.seeds), dtype=int)
                excluded = set(json.loads(seed_row.excluded))
                expected, n_clamped = direct_iteration(edges, scores, n, lam, support, arguments["a"])
                actual, _ = op.rank(op.basis(support), list(range(len(support))), support)
                error = float(np.abs(expected-actual).sum())
                maximum_error = max(maximum_error, error)
                assert error < 1e-11, (market, lam, error)
                candidates = np.array([i for i in range(n) if i not in excluded])
                group_nodes = {i for i, account in enumerate(accounts) if account in groups[seed_row.group]}
                remaining = group_nodes - excluded
                budget = len(remaining)
                rank_values = {
                    "evidence": -z[candidates], "ppr": -expected[candidates],
                    "fusion": (rankdata(-z[candidates]) + rankdata(-expected[candidates]))/2,
                }
                rows = trials[(trials.market == market) & (trials.group == seed_row.group)
                    & (trials.experiment == seed_row.experiment) & (trials.condition == seed_row.condition)
                    & (trials.k == seed_row.k) & (trials.subset == seed_row.subset) & (trials["lambda"] == lam)]
                assert len(rows) == len(metadata.get("methods", ["evidence", "ppr", "fusion"]))
                orders = {method: candidates[np.lexsort((candidates, values))]
                          for method, values in rank_values.items()}
                orders.update(direct_tracing_orders(edges, scores, n, lam, support, z, candidates))
                for _, row in rows.iterrows():
                    order = orders[row.method]
                    top = set(order[:budget])
                    expected_metrics = [len(top & remaining)/budget,
                        len(set(order[:5*budget]) & remaining)/budget,
                        sum(accounts[i] in malicious_accounts for i in top)/budget]
                    np.testing.assert_allclose(row[METRICS].to_numpy(dtype=float), expected_metrics,
                                               atol=1e-12, err_msg=f"{market}/{lam}/{seed_row.experiment}/{row.method}")
                    assert row.L == budget and row.n_seeds == len(support)
                    checked_metrics += 3
                clamp_rows.append(n_clamped)
            print(f"Verified {market}, lambda={lam:g}", flush=True)
    report = dict(status="passed", evaluator_sha256=sha(Path(__file__).with_name("evaluate_group_recovery.py")),
                  max_l1_difference_from_independent_power_iteration=maximum_error,
                  individually_recomputed_metric_values=checked_metrics,
                  old_denominator_clamp_affected_rows=max(clamp_rows),
                  trial_rows=len(trials), summary_rows=len(summary), paired_pooling_draws=pool_count,
                  seed_supports_audited=audited_seeds, statistical_rows_independently_recomputed=audited_statistics,
                  descriptive_tables=descriptives, verifier_sha256=sha(__file__),
                  bootstrap_draws=arguments["bootstrap"], smoke_test=metadata["smoke_test"])
    (results / "correctness_checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--samples-per-condition", type=int, default=2)
    parser.add_argument("--tables-only", action="store_true", help="Audit all saved tables without repeating numerical PPR checks")
    args = parser.parse_args()
    if args.samples_per_condition < 1:
        raise ValueError("At least one independent restart per condition is required")
    main(args.results, args.samples_per_condition, args.tables_only)
