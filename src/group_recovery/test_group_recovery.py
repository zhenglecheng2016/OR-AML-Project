"""Numerical/protocol regression tests; run python -m unittest discover -s group_recovery."""
import tempfile
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_group_recovery import (DirectTracing, JointPPR, METRICS, group_bootstrap, incident_scores,
                                    graph_without_preprocessing_cache, load_groups, make_trials, market_graph_path, rankings, recovery,
                                    registry_ownership, seed_pools, tracing_tables, reviewer_contrasts)
from evaluate_group_recovery import seed_masks_from_live_predictions
from verify_group_recovery import (audit_statistics, audit_tracing_tables,
                                   direct_tracing_orders, paired_pooling_count)


class RecoveryTests(unittest.TestCase):
    def test_market_graph_path_accepts_filename_case_on_linux(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "US Bank_graph.npz"
            path.touch()
            self.assertEqual(market_graph_path(Path(directory), "US bank"), path)
            with self.assertRaises(FileNotFoundError):
                market_graph_path(Path(directory), "Germany Bank")

    def test_live_seed_masks_use_model_scores_and_training_labels(self):
        markets = {
            "A": dict(accounts=np.array(["a", "b"]), edges=np.array([[0, 1]]),
                      labels=np.array([1]), train_idx=np.array([0]), federated=np.array([.2])),
            "B": dict(accounts=np.array(["a", "c"]), edges=np.array([[0, 1]]),
                      labels=np.array([0]), train_idx=np.array([0]), federated=np.array([.2])),
        }
        masks = seed_masks_from_live_predictions(markets, .4, .5)
        np.testing.assert_array_equal(masks["A"]["local"], [True, True])
        np.testing.assert_array_equal(masks["B"]["local"], [False, False])
        np.testing.assert_array_equal(masks["B"]["shared"], [True, False])

    def test_graph_loader_recomputes_features_without_preprocessing_file(self):
        import torch

        class IdentityAdjacency:
            @staticmethod
            def normalize_torch_sparse_adj(edges, n):
                diagonal = torch.arange(n).repeat(2, 1)
                return torch.sparse_coo_tensor(diagonal, torch.ones(n), (n, n))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "M_graph.npz"
            np.savez_compressed(path, feat=np.arange(12).reshape(3, 4),
                                edges=np.array([[0, 1], [1, 2]]),
                                edge_attrs=np.ones((2, 2)), edge_labels=np.array([0, 1]),
                                train_idx=np.array([0]), test_idx=np.array([1]),
                                account_membership=np.zeros(3),
                                idx_to_account={0: "a", 1: "b", 2: "c"},
                                account_to_idx={"a": 0, "b": 1, "c": 2},
                                edge_txn_idx=np.arange(2))
            graph, _ = graph_without_preprocessing_cache(
                IdentityAdjacency(), "M", path, torch.device("cpu"))
            self.assertEqual(len(graph.x_list), 4)
            for features in graph.x_list:
                torch.testing.assert_close(features, graph.x)
            self.assertFalse((Path(directory) / "M_xlist.npz").exists())

    def test_bidirectional_ppr_keeps_self_loop_once_and_shorter_walks(self):
        edges = np.array([[0, 0], [0, 1], [2, 1]])
        scores = np.array([.2, .3, .7])
        weighted = np.array([[.2, .3, 0.], [.3, 0., .7], [0., .7, 0.]])
        expected = weighted / weighted.sum(axis=1, keepdims=True)
        for alpha in (.1, .3, .5, .8):
            both = JointPPR(edges, scores, 3, 1., alpha, both=True)
            np.testing.assert_allclose(both.qt.T.toarray(), expected, atol=1e-14)
            basis = both.basis(np.array([0]))
            rank, residual = both.rank(basis, [0], np.array([0]))
            self.assertLess(residual, 1e-9)
            self.assertAlmostEqual(rank.sum(), 1.)
        directed = JointPPR(edges, scores, 3, 1., .1)
        self.assertFalse(np.allclose(directed.qt.toarray(), both.qt.toarray()))

    def test_local2k_pooling_uses_three_arm_union_and_common_budget(self):
        members = np.arange(20)
        local, foreign = members[:12], members[12:]
        original = make_trials(members, local, foreign, {}, [1, 2, 3, 5], 2,
                               np.random.default_rng(42))
        trials = make_trials(members, local, foreign, {}, [1, 2, 3], 2,
                             np.random.default_rng(42), local2k_ks=(1, 2, 3))
        for old, new in zip([t for t in original if t[0] == "known" and t[1] < 5],
                            [t for t in trials if t[0] == "known"]):
            np.testing.assert_array_equal(old[4], new[4])
        for old in original:
            if old[0] != "pooling" or old[1] == 5:
                continue
            match = [new for new in trials if new[:4] == old[:4]]
            self.assertEqual(len(match), 1)
            np.testing.assert_array_equal(old[4], match[0][4])
        for k in (1, 2, 3):
            for rep in (0, 1):
                arms = {condition: (seeds, excluded) for experiment, size, subset,
                        condition, seeds, excluded in trials
                        if experiment == "pooling" and size == k and subset == rep}
                self.assertEqual(set(arms), {"local", "pooled", "local2k"})
                shared = arms["local"][1]
                self.assertEqual(len(shared), 3*k)
                self.assertEqual(20-len(shared), 20-3*k)
                self.assertTrue(all(np.array_equal(excluded, shared) for _, excluded in arms.values()))
                self.assertEqual(len(arms["local"][0]), k)
                self.assertEqual(len(arms["pooled"][0]), 2*k)
                self.assertEqual(len(arms["local2k"][0]), 2*k)
                self.assertTrue(set(arms["local"][0]).issubset(arms["pooled"][0]))
                self.assertTrue(set(arms["local"][0]).issubset(arms["local2k"][0]))
                self.assertTrue(set(arms["local2k"][0]).issubset(local))

        # Even a cell dropped for lack of 2k local members must consume its
        # historical local/foreign draws before the next k's known seeds.
        narrow_local, narrow_foreign = members[:3], members[3:6]
        old = make_trials(members, narrow_local, narrow_foreign, {}, [1, 2, 3], 2,
                          np.random.default_rng(91))
        new = make_trials(members, narrow_local, narrow_foreign, {}, [1, 2, 3], 2,
                          np.random.default_rng(91), local2k_ks=(1, 2, 3))
        old_known = [t[4] for t in old if t[0] == "known"]
        new_known = [t[4] for t in new if t[0] == "known"]
        for earlier, later in zip(old_known, new_known):
            np.testing.assert_array_equal(earlier, later)

    def test_alpha_bootstrap_pairs_methods_within_alpha(self):
        rows = []
        for group in (1, 2, 3):
            for alpha in (.1, .3):
                for method, value in (("ppr", .1), ("ppr_both", .2)):
                    rows.append(dict(market="M", group=group, experiment="known", k=1,
                                     condition="known", **{"lambda": .1}, alpha=alpha,
                                     method=method, **{metric: value for metric in METRICS}))
        _, differences = group_bootstrap(pd.DataFrame(rows), 20, 42)
        self.assertFalse(differences.empty)
        for row in differences.itertuples():
            self.assertEqual(json.loads(row.left)[2], json.loads(row.right)[2])
            self.assertAlmostEqual(row.difference, .1)

    def test_tracing_weights_direction_duplicates_and_zero_weight_links(self):
        edges = np.array([[0, 2], [0, 2], [1, 2], [3, 0], [0, 4], [0, 0], [2, 1]])
        scores = np.array([.2, .3, .4, .8, 0., .9, .7])
        seeds, candidates = np.array([0, 1]), np.arange(2, 8)
        z = np.array([0., 0., .1, .2, .1, .9, .8, .9])
        for lam in [0, .1, .5, 1]:
            tracing = DirectTracing(edges, scores, 8, lam)
            out, linked = tracing.scores(seeds)
            both, both_linked = tracing.scores(seeds, both=True)
            self.assertAlmostEqual(out[2], 3*(1-lam) + .9*lam)
            self.assertAlmostEqual(out[3], 0)
            self.assertAlmostEqual(both[2], 4*(1-lam) + 1.6*lam)
            self.assertAlmostEqual(both[3], 1-lam + .8*lam)
            self.assertAlmostEqual(both[0], 1-lam + .9*lam)  # self-loop once
            self.assertTrue(linked[4] and both_linked[4])  # even at lambda=1
            orders = tracing.rankings(seeds, z, candidates)
            np.testing.assert_array_equal(orders["tracing_outgoing"], [2, 4, 5, 7, 6, 3])
            np.testing.assert_array_equal(orders["tracing_both"], [2, 3, 4, 5, 7, 6])
            independent = direct_tracing_orders(edges, scores, 8, lam, seeds, z, candidates)
            for method in orders:
                np.testing.assert_array_equal(orders[method], independent[method])

    def test_tracing_random_multigraph_and_pooling_union_exclusion(self):
        rng = np.random.default_rng(91)
        edges = rng.integers(12, size=(50, 2))
        scores = rng.choice([0., .2, .8, 1.], size=50)
        z = rng.random(15)
        members = np.arange(12)
        trials = make_trials(members, members[:6], members[6:], {}, [1, 2, 3, 5], 2, rng)
        for lam in [0, .1, .5, 1]:
            tracing = DirectTracing(edges, scores, 15, lam)
            for experiment, k, rep, condition, seeds, excluded in trials:
                candidates = np.setdiff1d(np.arange(15), excluded)
                expected = direct_tracing_orders(edges, scores, 15, lam, seeds, z, candidates)
                for method, order in tracing.rankings(seeds, z, candidates).items():
                    np.testing.assert_array_equal(order, expected[method])
                    np.testing.assert_array_equal(np.sort(order), candidates)
                    self.assertFalse(set(order) & set(excluded))
        # No outgoing edges: rank all candidates solely by evidence.
        tracing = DirectTracing(edges, scores, 15, 1)
        candidates = np.arange(14)
        for order in tracing.rankings(np.array([14]), z, candidates).values():
            np.testing.assert_array_equal(order, candidates[np.lexsort((candidates, -z[candidates]))])

    def test_tracing_tables_pairing_orientation_and_legacy_invariance(self):
        rows = []
        for market, group in [("A", 1), ("B", 1), ("B", 2), ("A", 3)]:
            for experiment, conditions in [("known", ["known"]), ("pooling", ["local", "pooled"])]:
                for condition in conditions:
                    for method, offset in [("ppr", .4), ("evidence", 0), ("fusion", .1),
                                           ("tracing_outgoing", .2), ("tracing_both", .3)]:
                        value = group * offset / 3 + .1 * (condition == "pooled")
                        rows.append(dict(market=market, group=group, experiment=experiment, k=1,
                            condition=condition, **{"lambda": 1}, method=method,
                            **{metric: value for metric in METRICS}))
        frame = pd.DataFrame(rows)
        summary, paired = group_bootstrap(frame, 2000, 42)
        old_summary, old_paired = group_bootstrap(frame[~frame.method.str.startswith("tracing")], 2000, 42)
        pd.testing.assert_frame_equal(old_summary, summary[~summary.method.str.startswith("tracing")].reset_index(drop=True))
        pd.testing.assert_frame_equal(old_paired, paired[~(paired.left.str.contains("tracing") |
            paired.right.str.contains("tracing"))].reset_index(drop=True))
        audit_statistics(frame, frame, summary, paired, dict(seed=42, bootstrap=2000))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            tracing_tables(summary, paired, output)
            self.assertGreater(audit_tracing_tables(output, frame, frame, summary,
                                                   dict(seed=42, bootstrap=2000)), 0)
            focused = pd.read_csv(output / "tracing_paired_differences.csv")
            self.assertEqual(set(focused.contrast), {"ppr_minus_tracing_outgoing",
                                                     "ppr_minus_tracing_both", "pooled_minus_local"})
            for row in focused.to_dict("records"):
                self.assertAlmostEqual(row["difference"], row["right_mean"] - row["left_mean"])
                if row["contrast"].startswith("ppr_minus"):
                    self.assertEqual(json.loads(row["right"])[2], "ppr")
                    self.assertGreater(row["ci_low"], 0)
                else:
                    self.assertAlmostEqual(row["difference"], .1)
            for experiment, filename in [("known", "known_member_tracing_table.csv"),
                                         ("pooling", "pooling_tracing_table.csv")]:
                table = pd.read_csv(output / filename)
                self.assertFalse(table.isna().any().any())
                self.assertEqual(set(table.metric), {"precision_at_L", "recall_at_5L"})
                self.assertTrue(table.experiment.eq(experiment).all())
                np.testing.assert_allclose(table.ppr_mean - table.tracing_outgoing_mean,
                                           table.ppr_minus_tracing_outgoing_difference)
            # Partial or deployed-only runs must still write valid empty tables.
            tracing_tables(summary[summary.experiment == "known"], paired[paired.experiment == "known"], output)
            self.assertTrue(pd.read_csv(output / "pooling_tracing_table.csv").empty)
            tracing_tables(summary.iloc[:0], paired.iloc[:0], output)
            self.assertTrue(pd.read_csv(output / "known_member_tracing_table.csv").empty)
            self.assertEqual(audit_tracing_tables(output, frame, frame, summary.iloc[:0],
                                                  dict(seed=42, bootstrap=2000)), 0)

    def test_joint_dangling_against_dense_stationary_solution(self):
        edges = np.array([[0, 1], [1, 2], [2, 1], [3, 4]])
        scores = np.array([.4, .2, .8, 0.])
        seeds = np.array([0, 3])
        for lam in [0, .1, .5, 1]:
            op = JointPPR(edges, scores, 6, lam)
            basis = op.basis(seeds)
            r, error = op.rank(basis, [0, 1], seeds)
            v = np.zeros(6)
            v[seeds] = .5
            # Build normalization independently from original edge list, not op.qt.
            adjacency = np.zeros((6, 6))
            for (src, dst), score in zip(edges, scores):
                adjacency[src, dst] += 1 - lam + lam * score
            degree = adjacency.sum(axis=1)
            q = np.divide(adjacency, degree[:, None], out=np.zeros_like(adjacency), where=degree[:, None] > 0)
            transition = q.T + np.outer(v, degree == 0)
            expected = np.linalg.solve(np.eye(6) - .9 * transition, .1 * v)
            np.testing.assert_allclose(r, expected, atol=1e-12)
            self.assertLess(error, 1e-12)
            self.assertAlmostEqual(r.sum(), 1)
        # This catches the tempting but incorrect mean-of-normalized-vectors shortcut.
        singles = [op.rank(basis, [i], seeds[i:i+1])[0] for i in range(2)]
        self.assertGreater(np.abs(r - np.mean(singles, axis=0)).sum(), .1)

    def test_edges_remain_directed_and_zero_weights_dangle(self):
        op = JointPPR(np.array([[0, 1]]), np.array([0.]), 3, 1)
        self.assertTrue(op.dangling.all())
        r, _ = op.rank(op.basis(np.array([0, 2])), [0, 1], np.array([0, 2]))
        np.testing.assert_allclose(r, [.5, 0, .5])
        op = JointPPR(np.array([[0, 1]]), np.array([1.]), 3, 0)
        r, _ = op.rank(op.basis(np.array([1])), [0], np.array([1]))
        np.testing.assert_allclose(r, [0, 1, 0])

    def test_evidence_counts_self_loop_once(self):
        z = incident_scores(np.array([[0, 0], [0, 1], [2, 1]]), np.array([1., .4, .6]), 4)
        np.testing.assert_allclose(z, [.7, .5, .6, 0])

    def test_candidates_fusion_ties_and_metrics(self):
        z = np.array([99., 4., 4., 0., 0., 0.])
        r = np.array([99., 0., 1., 3., 0., 0.])
        orders = rankings(z, r, np.arange(1, 6))
        np.testing.assert_array_equal(orders["evidence"], [1, 2, 3, 4, 5])
        self.assertEqual(orders["fusion"][0], 2)
        self.assertEqual(len(orders["ppr"]), 5)  # zero scores remain eligible
        group = np.array([True, True, False, True, False, False])
        malicious = np.array([True, True, True, True, False, False])
        values = recovery(orders["evidence"], group, malicious, 2)
        self.assertEqual(values["precision_at_L"], .5)
        self.assertEqual(values["recall_at_5L"], 1)
        self.assertEqual(values["malicious_precision_at_L"], 1)

    def test_sampling_and_pooling_exclusion(self):
        members = np.arange(12)
        deployed = {"local": np.isin(members, [0, 1]), "shared": np.zeros(12, bool)}
        trials = make_trials(members, members[:6], members[6:], deployed,
                             [1, 2, 3, 5], 10, np.random.default_rng(2))
        self.assertEqual(sum(t[0] == "known" for t in trials), 40)
        for k in [1, 2, 3, 5]:
            pair = [t for t in trials if t[0] == "pooling" and t[1] == k]
            self.assertEqual(len(pair), 20)
            for left, right in zip(pair[::2], pair[1::2]):
                self.assertEqual(len(left[4]), k)
                self.assertEqual(len(right[4]), 2*k)
                np.testing.assert_array_equal(left[5], right[5])
                self.assertTrue(set(left[4]) <= set(right[4]))
                self.assertTrue(set(left[4]) <= set(members[:6]))
        six = make_trials(np.arange(6), np.arange(3), np.arange(3, 6), {}, [1, 2, 3, 5], 10, np.random.default_rng(2))
        self.assertFalse(any(t[0] == "known" and t[1] == 5 for t in six))
        self.assertFalse(any(t[0] == "pooling" and t[1] == 3 for t in six))
        self.assertEqual(sum(t[0] == "deployed" for t in trials), 1)

    def test_paired_group_bootstrap_and_equal_global_group_weight(self):
        rows = []
        # Group 1 appears twice; group 2 once. Overall = (0 + 1)/2, not 1/3.
        for market, group, value in [("A", 1, 0.), ("B", 1, 0.), ("A", 2, 1.)]:
            for method in ["evidence", "ppr"]:
                rows.append(dict(market=market, group=group, experiment="known", k=1,
                    condition="known", **{"lambda": 0}, method=method,
                    **{metric: value for metric in METRICS}))
        frame = pd.DataFrame(rows)
        summary, paired = group_bootstrap(frame, 2000, 42)
        np.testing.assert_allclose(summary[summary.market == "Overall"]["mean"], .5)
        np.testing.assert_allclose(paired[["difference", "ci_low", "ci_high"]], 0)
        self.assertTrue((summary.valid_draws == 2000).all())
        again, _ = group_bootstrap(frame, 2000, 42)
        pd.testing.assert_frame_equal(summary, again)

    def test_pattern_groups_and_account_collision_rejection(self):
        text = ("BEGIN LAUNDERING ATTEMPT - TEST\n"
                "date,001,A,002,B,1,x,1,x,x,1\n"
                "date,001,A,003,C,1,x,1,x,x,0\n"
                "END LAUNDERING ATTEMPT\n")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "patterns.txt"
            path.write_text(text)
            self.assertEqual(load_groups(path), {0: {"A", "B"}})
            path.write_text(text.replace("003,C", "003,A"))
            with self.assertRaises(ValueError):
                load_groups(path)

    def test_bootstrap_resamples_exact_eligible_cohort(self):
        rows = []
        for group in range(50):
            for condition in (["local", "shared"] if group == 0 else ["local"]):
                rows.append(dict(market="A", group=group, experiment="deployed", k=0,
                    condition=condition, **{"lambda": 0}, method="ppr",
                    **{metric: .2 if condition == "local" else .7 for metric in METRICS}))
        summary, paired = group_bootstrap(pd.DataFrame(rows), 2000, 42)
        # A one-group cohort must be drawn exactly once on every replicate,
        # not zero or several times as part of a 50-group union bootstrap.
        self.assertTrue(summary.valid_draws.eq(2000).all())
        self.assertTrue(paired.valid_draws.eq(2000).all())
        shared = summary[summary.condition == "shared"]
        np.testing.assert_allclose(shared[["mean", "ci_low", "ci_high"]], .7)
        np.testing.assert_allclose(paired[["difference", "ci_low", "ci_high"]], .5)

    def test_overall_contrasts_pair_markets_before_averaging(self):
        cells = [(1, "A", "local", 0.), (1, "A", "shared", .2),
                 (1, "B", "shared", 1.), (2, "B", "local", .5),
                 (2, "B", "shared", .6), (3, "A", "local", 0.), (3, "B", "shared", 1.)]
        rows = [dict(market=m, group=g, experiment="deployed", k=0, condition=c,
                     **{"lambda": 0}, method="ppr", **{metric: value for metric in METRICS})
                for g, m, c, value in cells]
        _, paired = group_bootstrap(pd.DataFrame(rows), 2000, 42)
        overall = paired[paired.market == "Overall"]
        np.testing.assert_allclose(overall.difference, .15)
        self.assertTrue(overall.n_paired_groups.eq(2).all())
        self.assertTrue(overall.n_paired_market_groups.eq(2).all())

    def test_registry_ownership_overrides_partition_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "partition.py"
            source.write_text("us_banks = ['Bank of Test']\nraise RuntimeError('must not execute')\n")
            registry = Path(directory) / "accounts.csv"
            registry.write_text("Bank Name,Bank ID,Account Number\nBank of Test #1,1,A\nGermany Bank #1,2,B\nCanada Bank #2,3,C\n")
            owners, banks = registry_ownership(registry, source, {"A", "B", "C"})
            self.assertEqual(owners, {"A": 0, "B": 1, "C": 6})
            self.assertEqual(banks, {"A": 1, "B": 2, "C": 3})
            with registry.open("a") as stream:
                stream.write("France Bank #2,4,A\n")
            with self.assertRaises(ValueError):
                registry_ownership(registry, source, {"A", "B", "C"})

    def test_pooling_requires_real_cross_border_connection(self):
        data = dict(accounts=np.array(["A", "B", "C", "D"]), owners=np.array([0, 1, 1, 1]),
                    edges=np.array([[1, 0], [2, 3]]))
        local, pooled = seed_pools("US bank", data, np.arange(4),
                                  {"US bank": {"A", "B", "C", "D"}, "Germany Bank": {"B", "C", "D"}})
        np.testing.assert_array_equal(local, [0])
        np.testing.assert_array_equal(pooled, [1])

    def test_random_multigraph_against_direct_power_iteration(self):
        rng = np.random.default_rng(1234)
        for lam in [0, .1, .5, 1]:
            # Duplicates, self-loops, isolated nodes and zero weights are included.
            edges = rng.integers(8, size=(30, 2))
            scores = rng.choice([0., .1, .5, 1.], size=30)
            weights = 1 - lam + lam * scores
            degree = np.bincount(edges[:, 0], weights=weights, minlength=10)
            p = np.divide(weights, degree[edges[:, 0]], out=np.zeros(30), where=degree[edges[:, 0]] > 0)
            seeds = np.array([0, 3, 9])
            restart = np.zeros(10)
            restart[seeds] = 1/3
            expected = np.ones(10)/10
            for _ in range(1000):
                updated = .9*(np.bincount(edges[:, 1], weights=p*expected[edges[:, 0]], minlength=10)
                              + expected[degree == 0].sum()*restart) + .1*restart
                delta = np.abs(updated - expected).sum()
                expected = updated
                if delta < 1e-14:
                    break
            op = JointPPR(edges, scores, 10, lam)
            observed, _ = op.rank(op.basis(seeds), [0, 1, 2], seeds)
            np.testing.assert_allclose(observed, expected, atol=1e-12)

    def test_verifier_accepts_runs_without_pooling(self):
        seeds = pd.DataFrame([dict(market="A", group=1, experiment="known", k=1,
                                   subset=0, condition="known", seeds="[0]", excluded="[0]")])
        self.assertEqual(paired_pooling_count(seeds), 0)

    def test_independent_bootstrap_audit_and_corruption_detection(self):
        rows = []
        for market, group, conditions in [("A", 3, ["local", "shared"]),
                ("B", 3, ["shared"]), ("A", 7, ["local", "shared"]), ("B", 9, ["local"])]:
            for condition in conditions:
                for method in ["ppr", "evidence"]:
                    for subset in range(3):
                        value = (group + subset)/20 + .1*(condition == "shared") + .05*(method == "ppr")
                        rows.append(dict(market=market, group=group, experiment="deployed", k=0,
                            condition=condition, **{"lambda": 0}, method=method, subset=subset,
                            **{metric: value for metric in METRICS}))
        trials = pd.DataFrame(rows)
        keys = ["market", "group", "experiment", "k", "condition", "lambda", "method"]
        means = trials.groupby(keys, as_index=False)[METRICS].mean()
        summary, differences = group_bootstrap(means, 211, 17)
        checked = audit_statistics(trials, means, summary, differences, dict(seed=17, bootstrap=211))
        self.assertEqual(checked, len(summary) + len(differences))
        corrupted = summary.copy()
        corrupted.loc[0, "ci_high"] += .1
        with self.assertRaises(AssertionError):
            audit_statistics(trials, means, corrupted, differences, dict(seed=17, bootstrap=211))


if __name__ == "__main__":
    unittest.main()
