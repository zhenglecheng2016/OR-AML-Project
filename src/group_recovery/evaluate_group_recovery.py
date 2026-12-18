"""Known-member, pooled-seed and deployed-seed recovery from frozen model weights.

Scores and seed masks are computed from the checkpoint and graph files at runtime.
The model is not retrained. CUDA is used when available.
Run with --help. See README.txt for estimands, provenance and output definitions.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.stats import rankdata

MARKETS = ["US bank", "Germany Bank", "France Bank", "Italy Bank", "Spain Bank",
           "China Bank", "Rest_countries"]
METRICS = ["precision_at_L", "recall_at_5L", "malicious_precision_at_L"]
CORRECTED_CHECKPOINT = "0c84c5812df2302f9061ca870ca01c6a8f69973b1be626c497f6345d4c7061ef"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def keyed_rng(seed, *keys):
    digest = hashlib.sha256(json.dumps(keys).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence(
        [seed, *np.frombuffer(digest[:16], dtype="<u4").tolist()]))


def load_groups(path, registry_banks=None):
    """Same attempt IDs/malicious-transaction endpoints as existing B1 helper."""
    groups, banks = {}, {}
    current, group_id = None, -1
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                if current is not None:
                    raise ValueError(f"Nested group at line {line_no}")
                current = set()
                group_id += 1
            elif line.startswith("END LAUNDERING ATTEMPT"):
                if current is None:
                    raise ValueError(f"Unexpected group end at line {line_no}")
                groups[group_id] = current
                current = None
            elif current is not None:
                row = [x.strip() for x in next(csv.reader([line]))]
                if len(row) != 11 or row[10] not in ("0", "1"):
                    raise ValueError(f"Invalid pattern transaction at line {line_no}")
                for bank, account in ((row[1], row[2]), (row[3], row[4])):
                    banks.setdefault(account, set()).add(int(bank))
                    if registry_banks is not None and registry_banks.get(account) != int(bank):
                        raise ValueError(f"Pattern/registry bank mismatch at line {line_no}")
                    if row[10] == "1":
                        current.add(account)
    if current is not None or not groups:
        raise ValueError("Incomplete/empty patterns file")
    if any(len(b) > 1 for b in banks.values()):
        raise ValueError("Account IDs reused across banks; account-only alignment is unsafe")
    return groups


def registry_ownership(accounts_path, partition_source, required_accounts):
    """Resolve actual account banks; graph account_membership is last-write-wins.

    The original bank-group builder mixes entity numbers with bank IDs, causing
    overlapping market lists. Use Bank Name from the account registry instead.
    Read only the literal US bank-name list from source; never execute that file.
    """
    tree = ast.parse(Path(partition_source).read_text(encoding="utf-8-sig"))
    assignments = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "us_banks" for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError("Cannot identify the original US bank-name classification")
    us_banks = ast.literal_eval(assignments[0])
    if not isinstance(us_banks, list) or not all(isinstance(x, str) for x in us_banks):
        raise ValueError("US bank-name classification must be a literal list of strings")
    registry = pd.read_csv(accounts_path, dtype=str, usecols=["Account Number", "Bank ID", "Bank Name"])
    registry = registry[registry["Account Number"].isin(required_accounts)].copy()
    if registry.isna().any().any() or required_accounts - set(registry["Account Number"]):
        raise ValueError("Missing account ownership in registry; define pooling before running item 2")
    registry["Bank ID"] = registry["Bank ID"].astype(int)
    base = registry["Bank Name"].str.replace(r"\s*#\d+", "", regex=True).str.strip()
    registry["owner"] = len(MARKETS) - 1
    for index, name in enumerate(MARKETS[1:-1], 1):
        registry.loc[base == name, "owner"] = index
    registry.loc[base.isin(us_banks) | (base == "US Bank"), "owner"] = 0
    ambiguity = registry.groupby("Account Number")[["Bank ID", "owner"]].nunique()
    if ambiguity.gt(1).any().any():
        raise ValueError("Account IDs reused across registry banks/markets; account-only pooling is unsafe")
    registry = registry.drop_duplicates("Account Number").set_index("Account Number")
    return registry.owner.to_dict(), registry["Bank ID"].to_dict()


def seed_pools(market, data, members, account_sets):
    """Foreign seeds must have an observed cross-border edge to a local customer."""
    local_node = data["owners"] == MARKETS.index(market)
    local = members[local_node[members]]
    src, dst = data["edges"].T
    crossing = local_node[src] != local_node[dst]
    border_nodes = np.zeros(len(local_node), dtype=bool)
    border_nodes[data["edges"][crossing].ravel()] = True
    pooled = np.array([u for u in members if not local_node[u] and border_nodes[u]
        and data["accounts"][u] in account_sets.get(MARKETS[int(data["owners"][u])], set())], dtype=int)
    return local, pooled


def incident_scores(edges, scores, n):
    src, dst = edges.T
    nonself = src != dst
    endpoints = np.r_[src, dst[nonself]]
    totals = np.bincount(endpoints, weights=np.r_[scores, scores[nonself]], minlength=n)
    count = np.bincount(endpoints, minlength=n)
    return np.divide(totals, count, out=np.zeros(n), where=count > 0)


class JointPPR:
    """Exact joint restart with dangling mass returned to that joint restart.

    Q has zero rows for dangling nodes. For v uniform on K, solve
    x = (I - (1-a) Q.T)^-1 v, then r=x/sum(x). This satisfies
    r=(1-a)*(Q.T@r + dangling_mass*v)+a*v.
    Unnormalized basis responses may be summed; normalized single-seed PPRs
    generally may NOT be averaged under this restart-dependent dangling rule.
    """

    def __init__(self, edges, scores, n, lam, a=.1, both=False):
        self.n, self.a = n, a
        weights = (1 - lam) + lam * scores
        if both:
            # W + W.T, counting a self-loop once. Reverse arcs retain the
            # original transaction's weight before outgoing normalization.
            w = sparse.csr_matrix((weights, edges.T), shape=(n, n))
            w = w + w.T - sparse.diags(w.diagonal())
            degree = np.asarray(w.sum(axis=1)).ravel()
            inverse = np.divide(1., degree, out=np.zeros(n), where=degree > 0)
            self.qt = (w.T @ sparse.diags(inverse)).tocsc()
        else:
            degree = np.bincount(edges[:, 0], weights=weights, minlength=n)
            values = np.divide(weights, degree[edges[:, 0]], out=np.zeros(len(edges)),
                               where=degree[edges[:, 0]] > 0)
            self.qt = sparse.csc_matrix((values, (edges[:, 1], edges[:, 0])), shape=(n, n))
        self.dangling = degree == 0
        self.factor = splu(sparse.eye(n, format="csc") - (1 - a) * self.qt)

    def basis(self, members, batch_size=16):
        result = np.empty((self.n, len(members)))
        for start in range(0, len(members), batch_size):
            ids = members[start:start + batch_size]
            rhs = np.zeros((self.n, len(ids)))
            rhs[ids, np.arange(len(ids))] = 1
            result[:, start:start + len(ids)] = self.factor.solve(rhs)
        return result

    def rank(self, basis, positions, seeds):
        x = basis[:, positions].mean(axis=1)
        if np.min(x) < -1e-10:
            raise RuntimeError("Negative PPR probability")
        r = np.maximum(x, 0)
        r /= r.sum()
        v = np.zeros(self.n)
        v[seeds] = 1 / len(seeds)
        update = (1 - self.a) * (self.qt @ r + r[self.dangling].sum() * v) + self.a * v
        residual = float(np.abs(update - r).sum())
        if residual > 1e-9:
            raise RuntimeError(f"Joint PPR residual too large: {residual}")
        return r, residual


class DirectTracing:
    """Unnormalized one-hop transaction sums; topology is separate from weight."""

    def __init__(self, edges, scores, n, lam):
        weights = (1 - lam) + lam * scores
        self.outgoing = sparse.csr_matrix((weights, edges.T), shape=(n, n))
        self.links = sparse.csr_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
        # Count a self-transaction once (seeds themselves are later excluded).
        self.both = self.outgoing + self.outgoing.T - sparse.diags(self.outgoing.diagonal())
        self.both_links = self.links + self.links.T - sparse.diags(self.links.diagonal())

    def scores(self, seeds, both=False):
        matrix, topology = (self.both, self.both_links) if both else (self.outgoing, self.links)
        return (np.asarray(matrix[seeds].sum(axis=0)).ravel(),
                np.asarray(topology[seeds].sum(axis=0)).ravel() > 0)

    def rankings(self, seeds, z, candidates):
        orders = {}
        for method, both in [("tracing_outgoing", False), ("tracing_both", True)]:
            scores, linked = self.scores(seeds, both)
            # Linked accounts first, even if the detector assigned zero weight.
            # Only unlinked accounts fall back to z; final ties use node index.
            priority = np.where(linked[candidates], scores[candidates], z[candidates])
            orders[method] = candidates[np.lexsort((candidates, -priority, ~linked[candidates]))]
        return orders


def rankings(z, r, candidates):
    """All nonexcluded nodes, including zero scores; ties resolve by node index.

    Component ranks for fusion are average ranks of ties, on candidates only.
    """
    z_rank = rankdata(-z[candidates], method="average")
    r_rank = rankdata(-r[candidates], method="average")
    return {
        "evidence": candidates[np.lexsort((candidates, -z[candidates]))],
        "ppr": candidates[np.lexsort((candidates, -r[candidates]))],
        "fusion": candidates[np.lexsort((candidates, (z_rank + r_rank) / 2))],
    }


def recovery(order, group_mask, malicious, budget):
    if budget <= 0 or len(order) < budget:
        raise ValueError("Oracle budget must be positive and fit the candidate set")
    # Remaining members are exactly L, including union exclusion in pooling.
    return dict(precision_at_L=float(group_mask[order[:budget]].sum() / budget),
                recall_at_5L=float(group_mask[order[:5 * budget]].sum() / budget),
                malicious_precision_at_L=float(malicious[order[:budget]].sum() / budget))


def make_trials(members, local, pooled, deployed, ks, repeats, rng, local2k_ks=(), local2k_rng=None):
    """Return (experiment,k,subset,condition,seeds,excluded) specifications."""
    trials = []
    if local2k_rng is None:
        local2k_rng = np.random.default_rng(0)
    size = len(members)
    if size >= 6:
        for k in ks:
            if k <= size - 2:
                for rep in range(repeats):
                    seeds = np.sort(rng.choice(members, k, replace=False))
                    trials.append(("known", k, rep, "known", seeds, seeds))
            old_eligible = len(local) >= k and len(pooled) >= k and size - 2*k >= 2
            eligible = old_eligible and (k not in local2k_ks or
                (len(local) >= 2*k and size - 3*k >= 2))
            if old_eligible:
                for rep in range(repeats):
                    chosen_local = np.sort(rng.choice(local, k, replace=False))
                    extra = np.sort(rng.choice(pooled, k, replace=False))
                    if not eligible:
                        continue
                    union = np.union1d(chosen_local, extra)
                    if k in local2k_ks:
                        # A separate stream leaves the original known/local/foreign
                        # seed draws unchanged for the lambda=0 regression check.
                        further_local = np.sort(local2k_rng.choice(
                            np.setdiff1d(local, chosen_local), k, replace=False))
                        union = np.union1d(union, further_local)
                    trials.append(("pooling", k, rep, "local", chosen_local, union))
                    trials.append(("pooling", k, rep, "pooled", np.union1d(chosen_local, extra), union))
                    if k in local2k_ks:
                        trials.append(("pooling", k, rep, "local2k",
                                       np.union1d(chosen_local, further_local), union))
    for condition, mask in deployed.items():
        seeds = members[mask[members]]
        if size >= 6 and 0 < len(seeds) <= size - 2:
            trials.append(("deployed", 0, 0, condition, seeds, seeds))
    return trials


def graph_without_preprocessing_cache(project_utils, name, graph_path, device):
    """Build the model input from the saved graph, recomputing three hops in memory."""
    import torch

    with np.load(graph_path, allow_pickle=True) as graph:
        data = {key: graph[key] for key in graph.files}
    edges = np.asarray(data["edges"], dtype=np.int64)
    features = torch.as_tensor(data["feat"][:, :-1], dtype=torch.float32)
    n = len(features)
    adjacency = project_utils.normalize_torch_sparse_adj(edges, n).to(device)
    propagated = [features.clone().to(device)]
    for _ in range(3):
        propagated.append(torch.spmm(adjacency, propagated[-1]))
    labels = np.asarray(data["edge_labels"], dtype=np.int64)
    train = np.asarray(data["train_idx"], dtype=np.int64)
    accounts = data["idx_to_account"].item()
    graph_object = SimpleNamespace(
        name=name, x=features.clone().to(device), x_list=propagated,
        edge_list=adjacency, edge_idx=torch.as_tensor(edges, dtype=torch.long).to(device),
        edge_attrs=torch.as_tensor(data["edge_attrs"], dtype=torch.float32).to(device),
        label=torch.as_tensor(labels, dtype=torch.long).to(device),
        train_idx=torch.as_tensor(train, dtype=torch.long).to(device),
        test_idx=torch.as_tensor(data["test_idx"], dtype=torch.long).to(device),
        account_mem=torch.as_tensor(data["account_membership"], dtype=torch.long).to(device),
        idx_to_account=accounts, account_to_idx=data["account_to_idx"].item(),
        edges_to_idx=data["edge_txn_idx"], num_pos_edges=int(labels.sum()))
    if "val_idx" in data:
        graph_object.val_idx = torch.as_tensor(data["val_idx"], dtype=torch.long).to(device)
    return graph_object, data


def market_graph_path(dataset, name):
    """Find the market graph even when filename case differs on Linux."""
    expected = f"{name}_graph.npz"
    matches = [path for path in dataset.glob("*_graph.npz") if path.name == expected]
    if not matches:
        matches = [path for path in dataset.glob("*_graph.npz")
                   if path.name.casefold() == expected.casefold()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one graph matching {expected!r} in {dataset}; found {len(matches)}")
    return matches[0]


def seed_masks_from_live_predictions(markets, threshold, label_weight):
    """Select local and shared-evidence seeds using only training labels."""
    positive_train = {}
    for name, d in markets.items():
        train = d["train_idx"]
        nodes = np.unique(d["edges"][train][d["labels"][train] == 1])
        positive_train[name] = set(d["accounts"][nodes])
    masks = {}
    for name, d in markets.items():
        clamped = d["federated"].copy()
        clamped[d["train_idx"]] = d["labels"][d["train_idx"]]
        local = incident_scores(d["edges"], clamped, len(d["accounts"]))
        shared_accounts = set().union(*(v for key, v in positive_train.items() if key != name))
        shared = np.array([account in shared_accounts for account in d["accounts"]])
        cross = np.clip((1 - label_weight) * local + label_weight * shared, 0, 1)
        masks[name] = {"local": local > threshold, "shared": cross > threshold}
    return masks


def load_inputs(args):
    """Compute scores and discovery seeds from the checkpoint and graph files."""
    import torch

    weights = args.weights.resolve()
    checkpoint_hash = sha(weights)
    if checkpoint_hash != args.expected_checkpoint:
        raise ValueError("Model weights do not match the corrected checkpoint")
    groups = load_groups(args.patterns)
    project = args.project.resolve()
    helper = (args.helper or project / "Theorem validation code/experiment_B_new.py").resolve()
    dataset = args.dataset.resolve()
    sys.path.insert(0, str(project))
    previous = Path.cwd()
    try:
        os.chdir(project)
        import importlib.util
        spec = importlib.util.spec_from_file_location("group_recovery_detector_helper", helper)
        b = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = b
        spec.loader.exec_module(b)
        project_utils = importlib.import_module("utils")
        b.set_seed(args.seed)
        graphs, markets, provenance = [], {}, []
        for name in MARKETS:
            graph_path = market_graph_path(dataset, name)
            graph, data = graph_without_preprocessing_cache(project_utils, name, graph_path, b.DEVICE)
            graphs.append(graph)
            accounts = np.array([str(graph.idx_to_account[i]) for i in range(len(graph.x))])
            edges = np.asarray(data["edges"], dtype=np.int64)
            labels = np.asarray(data["edge_labels"], dtype=np.int64)
            train = np.asarray(data["train_idx"], dtype=np.int64)
            if len(set(accounts)) != len(accounts) or edges.shape != (len(labels), 2):
                raise ValueError(f"Invalid graph accounts or edges: {name}")
            markets[name] = dict(accounts=accounts, edges=edges, labels=labels,
                                 train_idx=train, saved_owners=data["account_membership"])
            provenance.append(dict(market=name, graph=str(graph_path), graph_sha256=sha(graph_path)))
        model = b.load_global_model(graphs, str(weights))
        for graph in graphs:
            markets[graph.name]["federated"] = b.get_edge_predictions(model, graph)
    finally:
        os.chdir(previous)
        sys.path.remove(str(project))
    required_accounts = set().union(*groups.values(), *(set(d["accounts"]) for d in markets.values()))
    owners, registry_banks = registry_ownership(args.accounts, args.partition_source, required_accounts)
    load_groups(args.patterns, registry_banks)
    masks = seed_masks_from_live_predictions(markets, args.seed_threshold, args.label_weight)
    for name, d in markets.items():
        d["owners"] = np.array([owners[x] for x in d["accounts"]], dtype=int)
        d["deployed"] = masks[name]
    provenance.insert(0, dict(weights=str(weights), checkpoint_sha256=checkpoint_hash,
                              helper=str(helper), helper_sha256=sha(helper),
                              seed_threshold=args.seed_threshold, label_weight=args.label_weight,
                              preprocessing="three propagation hops recomputed in memory"))
    return groups, markets, owners, provenance


def group_bootstrap(frame, draws, seed):
    """Paired global-group resampling; subsets have already been averaged.

    Overall first averages a group's eligible markets, then weights groups equally.
    Configurations on identical eligible groups share bootstrap indices. Each
    cohort resamples exactly its own n groups n times. Overall contrasts pair
    market/group observations BEFORE averaging markets within global groups.
    """
    summaries, differences = [], []
    config = ["condition", "lambda"] + (["alpha"] if "alpha" in frame else []) + ["method"]
    scopes = [(name, d) for name, d in frame.groupby("market")]
    scopes.append(("Overall", frame))
    for scope, data in scopes:
        for (experiment, k), raw_cell in data.groupby(["experiment", "k"]):
            cell = raw_cell.groupby(["group", *config], as_index=False)[METRICS].mean()
            count_cache = {}

            def resample(group_ids):
                cohort = tuple(int(g) for g in group_ids)
                if cohort not in count_cache:
                    rng = keyed_rng(seed, "bootstrap", scope, experiment, int(k), cohort)
                    n = len(cohort)
                    counts = np.zeros((draws, n), dtype=np.int32)
                    for start in range(0, draws, 100):
                        sample = rng.integers(n, size=(min(100, draws - start), n))
                        for offset, row in enumerate(sample):
                            counts[start + offset] = np.bincount(row, minlength=n)
                    count_cache[cohort] = counts
                return count_cache[cohort]

            for metric in METRICS:
                pivot = cell.pivot(index="group", columns=config, values=metric).sort_index()
                raw_pivot = raw_cell.pivot(index=["group", "market"], columns=config, values=metric)
                for column in pivot.columns:
                    values = pivot[column].dropna()
                    b = resample(values.index) @ values.to_numpy() / len(values)
                    lo, hi = np.quantile(b, [.025, .975])
                    summaries.append(dict(market=scope, experiment=experiment, k=k,
                        **dict(zip(config, column)), metric=metric, mean=float(values.mean()),
                        ci_low=lo, ci_high=hi, n_groups=len(values), valid_draws=len(b)))
                for j, left in enumerate(pivot.columns):
                    for h in range(j + 1, len(pivot.columns)):
                        right = pivot.columns[h]
                        # Within-condition method differences, seed-condition
                        # differences, and lambda differences at fixed method.
                        if sum(x != y for x, y in zip(left, right)) != 1:
                            continue
                        if "alpha" in config and left[config.index("alpha")] != right[config.index("alpha")]:
                            continue  # The requested contrasts use the same walk length.
                        # Intersect at market/group level; averaging first can
                        # confound a seed effect with different eligible markets.
                        matched = raw_pivot.loc[:, [left, right]].dropna()
                        if matched.empty:
                            continue
                        paired = matched.groupby(level="group").mean().sort_index()
                        diff = paired[right] - paired[left]
                        b = resample(diff.index) @ diff.to_numpy() / len(diff)
                        lo, hi = np.quantile(b, [.025, .975])
                        differences.append(dict(market=scope, experiment=experiment, k=k,
                            left=json.dumps([str(left[0]), *[float(x) for x in left[1:-1]], str(left[-1])]),
                            right=json.dumps([str(right[0]), *[float(x) for x in right[1:-1]], str(right[-1])]), metric=metric,
                            difference=float(diff.mean()), left_mean=float(paired[left].mean()),
                            right_mean=float(paired[right].mean()), ci_low=lo, ci_high=hi,
                            n_paired_groups=len(diff), n_paired_market_groups=len(matched), valid_draws=len(b)))
    return pd.DataFrame(summaries), pd.DataFrame(differences)


def tracing_tables(summary, differences, output):
    """Focused numeric tables; explicit PPR-minus-tracing and pooled-minus-local."""
    methods = {"ppr", "ppr_both", "tracing_outgoing", "tracing_both"}
    metrics = {"precision_at_L", "recall_at_5L"}
    selected = summary[summary.experiment.isin(["known", "pooling"])
                       & summary.method.isin(methods) & summary.metric.isin(metrics)]
    keys = ["market", "experiment", "k", "condition", "lambda"]
    if "alpha" in selected:
        keys.append("alpha")
    keys.append("metric")
    wide = selected.pivot(index=keys, columns="method",
                          values=["mean", "ci_low", "ci_high", "n_groups"])
    wide.columns = [f"{method}_{stat}" for stat, method in wide.columns]
    wide = wide.reset_index()
    contrasts = []
    for row in differences.to_dict("records"):
        if row["experiment"] not in {"known", "pooling"} or row["metric"] not in metrics:
            continue
        left, right = json.loads(row["left"]), json.loads(row["right"])
        variants = {"ppr", "ppr_both"}
        tracing_methods = {"tracing_outgoing", "tracing_both"}
        if left[:-1] == right[:-1] and ({left[-1], right[-1]} & variants) and (
                {left[-1], right[-1]} & tracing_methods):
            if left[-1] in variants:
                left, right = right, left
                row["difference"] *= -1
                row["ci_low"], row["ci_high"] = -row["ci_high"], -row["ci_low"]
                row["left_mean"], row["right_mean"] = row["right_mean"], row["left_mean"]
            row.update(contrast=f"{right[-1]}_minus_{left[-1]}", condition=right[0],
                       **{"lambda": right[1]}, method=right[-1])
            if "alpha" in selected:
                row["alpha"] = right[2]
        elif (row["experiment"] == "pooling" and left[0] == "local" and right[0] == "pooled"
              and left[1:] == right[1:] and left[-1] in methods):
            row.update(contrast="pooled_minus_local", condition="pooled-minus-local",
                       **{"lambda": right[1]}, method=right[-1])
            if "alpha" in selected:
                row["alpha"] = right[2]
        else:
            continue
        row.update(left=json.dumps(left), right=json.dumps(right))
        contrasts.append(row)
    paired = pd.DataFrame(contrasts, columns=[*differences.columns, "contrast", "condition", "lambda", "alpha", "method"] if "alpha" in selected
                          else [*differences.columns, "contrast", "condition", "lambda", "method"])
    paired.to_csv(output / "tracing_paired_differences.csv", index=False)
    for experiment, filename in [("known", "known_member_tracing_table.csv"),
                                 ("pooling", "pooling_tracing_table.csv")]:
        table = wide[wide.experiment == experiment].copy()
        for variant in ["ppr", "ppr_both"]:
            if variant not in selected.method.values:
                continue
            for method in ["tracing_outgoing", "tracing_both"]:
                label = f"{variant}_minus_{method}"
                delta = paired[(paired.experiment == experiment) & (paired.contrast == label)]
                stats = ["difference", "ci_low", "ci_high", "n_paired_groups"]
                table = table.merge(delta[[*keys, *stats]].rename(
                    columns={stat: f"{label}_{stat}" for stat in stats}), on=keys, how="left", validate="one_to_one")
        table.to_csv(output / filename, index=False)


def reviewer_contrasts(differences, output):
    """Orient paired intervals toward the requested PPR and pooling contrasts."""
    ppr_rows, pooling_rows = [], []
    for source in differences.to_dict("records"):
        left, right = json.loads(source["left"]), json.loads(source["right"])
        if left[:-1] == right[:-1]:
            methods = {left[-1], right[-1]}
            for variant in ("ppr", "ppr_both"):
                for comparator in ("ppr", "tracing_both", "evidence", "fusion"):
                    if variant == comparator or methods != {variant, comparator}:
                        continue
                    row = source.copy()
                    if right[-1] != variant:
                        row["difference"] = -row["difference"]
                        row["ci_low"], row["ci_high"] = -row["ci_high"], -row["ci_low"]
                        row["left_mean"], row["right_mean"] = row["right_mean"], row["left_mean"]
                    row.update(variant=variant, comparator=comparator,
                               comparison=f"{variant} minus {comparator}",
                               condition=left[0], **{"lambda": left[1]}, alpha=left[2])
                    ppr_rows.append(row)
        if source["experiment"] == "pooling" and left[1:] == right[1:]:
            conditions = {left[0], right[0]}
            for minuend, subtrahend in (("pooled", "local2k"), ("local2k", "local")):
                if conditions != {minuend, subtrahend}:
                    continue
                row = source.copy()
                if right[0] != minuend:
                    row["difference"] = -row["difference"]
                    row["ci_low"], row["ci_high"] = -row["ci_high"], -row["ci_low"]
                    row["left_mean"], row["right_mean"] = row["right_mean"], row["left_mean"]
                row.update(comparison=f"{minuend} minus {subtrahend}",
                           condition=minuend, **{"lambda": left[1]}, alpha=left[2], method=left[-1])
                pooling_rows.append(row)
    base_columns = list(differences.columns)
    pd.DataFrame(ppr_rows, columns=[*base_columns, "variant", "comparator", "comparison", "condition", "lambda", "alpha"]).to_csv(
        output / "ppr_variant_paired_differences.csv", index=False)
    pd.DataFrame(pooling_rows, columns=[*base_columns, "comparison", "condition", "lambda", "alpha", "method"]).to_csv(
        output / "pooling_local2k_paired_differences.csv", index=False)


def descriptive_outputs(groups, markets, owners, output):
    size_rows, seed_rows = [], []
    for group, accounts in groups.items():
        size_rows.append(dict(market="Global annotation", group=group, size=len(accounts)))
        for name, d in markets.items():
            members = np.flatnonzero(np.isin(d["accounts"], list(accounts)))
            size_rows.append(dict(market=name, group=group, size=len(members)))
            for condition, mask in d["deployed"].items():
                count = int(mask[members].sum())
                status = ("absent" if not len(members) else "group_below_6" if len(members) < 6
                          else "no_seeds" if count == 0 else "fewer_than_2_remaining"
                          if len(members) - count < 2 else "eligible")
                seed_rows.append(dict(market=name, group=group, condition=condition,
                    group_size=len(members), n_seeds=count, remaining=len(members) - count,
                    recovery_status=status))
    sizes = pd.DataFrame(size_rows)
    sizes.to_csv(output / "group_sizes.csv", index=False)
    sizes.groupby(["market", "size"]).size().rename("n_groups").reset_index().to_csv(
        output / "group_size_distribution.csv", index=False)
    present = sizes[sizes["size"] > 0]
    present.groupby("market")["size"].describe(percentiles=[.25, .5, .75, .9]).to_csv(
        output / "group_size_summary.csv")
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(output / "deployed_seed_counts.csv", index=False)
    # Histograms include every group present in a market, including zero seeds.
    hist = seeds[seeds.group_size > 0].groupby(["market", "condition", "n_seeds"]).size()
    hist.rename("n_groups").reset_index().to_csv(output / "deployed_seed_histograms.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(markets), 1, figsize=(9, 2.7 * len(markets)), squeeze=False)
    for ax, (name, data) in zip(axes[:, 0], seeds[seeds.group_size > 0].groupby("market", sort=False)):
        maximum = int(data.n_seeds.max())
        x = np.arange(maximum + 1)
        for condition, offset in [("local", -.2), ("shared", .2)]:
            counts = data[data.condition == condition].n_seeds.value_counts().reindex(x, fill_value=0)
            ax.bar(x + offset, counts, width=.4, label=condition)
        ax.set(title=name, xlabel="Deployed seeds belonging to group", ylabel="Groups")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "deployed_seed_histograms.png", dpi=160)
    plt.close(fig)
    return sizes, seeds


def run(args):
    groups, markets, owners, provenance = load_inputs(args)
    account_sets = {name: set(d["accounts"]) for name, d in markets.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    sizes, seed_counts = descriptive_outputs(groups, markets, owners, args.output)
    ownership_audit = []
    for name, d in markets.items():
        local = d["owners"] == MARKETS.index(name)
        ownership_audit.append(dict(market=name, n_nodes=len(local),
            saved_owner_disagreements=int(np.sum(d["owners"] != d["saved_owners"])),
            edges_without_registry_local_endpoint=int(np.sum(~local[d["edges"]].any(axis=1)))))
    pd.DataFrame(ownership_audit).to_csv(args.output / "ownership_audit.csv", index=False)
    metadata = dict(arguments=vars(args), status="running", input_files=provenance,
        script_sha256=sha(__file__), patterns_sha256=sha(args.patterns),
        ownership_encoding=dict(enumerate(MARKETS)),
        ownership_source=dict(accounts=str(args.accounts.resolve()), accounts_sha256=sha(args.accounts),
            classification_source=str(args.partition_source.resolve()), classification_sha256=sha(args.partition_source),
            rule="Actual account-registry Bank Name; saved graph account_membership is NOT used for customer ownership"),
        restart="Joint uniform restart, total mass one, solved by sparse resolvent then normalization; not mean of normalized singleton vectors",
        dangling="Return dangling mass to the same joint restart vector",
        transition="ppr uses directed edges; ppr_both uses W+W.T with self-loops counted once; each operator row-normalized; weights=(1-lambda)+lambda*edge_score",
        scores="Raw frozen federated probabilities" if args.score_mode == "federated" else "Frozen federated probabilities with existing TRAIN-label replacement",
        evidence="z_u = mean incident edge score (self-loop counted once); same scores as transition; no shared-label boost",
        fusion="Average of detector-evidence rank and directed ppr rank at the same alpha; ppr_both is compared against this unchanged fusion baseline",
        methods=["evidence", "ppr", "ppr_both", "fusion", "tracing_outgoing", "tracing_both"],
        tracing="Sum (1-lambda)+lambda*edge_score over retained graph transactions from seeds (outgoing) or either direction (both); no row or seed-count normalization. Actual links with zero weight precede unlinked accounts; unlinked accounts rank by z; other ties by node index. Same scores, seeds, exclusions and budgets as PPR.",
        candidates="All market nodes except supplied seeds; pooling k in local2k_ks excludes the same 3k union in local/pooled/local2k; other pooling k excludes the same 2k union; includes zero-score nodes",
        ties="Node index for final ties; fusion averages tie-averaged component ranks on candidates",
        recall="Top min(5L,N_candidates) recovered group members / remaining candidate group members L; supplied seeds do not count",
        malicious="Member of any annotated group, including overlapping groups; not all-edge label proxy",
        pooling="For k in local2k_ks, choose k registry-local, k further registry-local, and k registry-foreign members; all arms exclude their 3k union and require L=|g in target|-3k >=2. Other k retain the prior two-arm 2k union. Foreign members require an observed border edge and presence in target and owner graphs.",
        deployed="For each group use intersection with the local/shared seed masks recomputed from model inference; >=6 members and >=2 remaining; k=0 in table denotes variable actual seed count, see n_seeds",
        subset_sampling="10 independent uniform k-subsets by default; no replacement within a subset, repeats allowed across draws; local2k extras use a separate keyed stream so prior seed draws remain unchanged",
        aggregation="Mean subsets within market/group first. Per-market mean groups; Overall mean markets within global group then mean global groups",
        uncertainty="2000 paired n-out-of-n group bootstrap draws per exact eligible cohort; shared draws for identical cohorts; contrasts pair market/group cells before averaging markets",
        limitations="Descriptive known-member recovery conditional on checkpoint, graph and freshly derived seeds; overlapping annotated groups are bootstrap units, not independent retraining runs",
        smoke_test=bool(args.max_groups or args.markets))
    save_json(args.output / "metadata.json", metadata)
    rows, seed_log, audits, checks = [], [], [], []
    all_malicious = set().union(*groups.values())
    for name, d in markets.items():
        if args.markets and name not in args.markets:
            continue
        n = len(d["accounts"])
        account_index = {account: i for i, account in enumerate(d["accounts"])}
        scores = d["federated"].astype(float).copy()
        if args.score_mode == "train-clamped":
            scores[d["train_idx"]] = d["labels"][d["train_idx"]]
        z = incident_scores(d["edges"], scores, n)
        malicious = np.isin(d["accounts"], list(all_malicious))
        plans = []
        for group, accounts in groups.items():
            members = np.array(sorted(account_index[x] for x in accounts if x in account_index), dtype=int)
            local, pooled = seed_pools(name, d, members, account_sets)
            if len(members) > 0:
                for k in args.ks:
                    audits.append(dict(market=name, group=group, k=k, size=len(members),
                        local_members=len(local), pooled_members=len(pooled),
                        known_eligible=len(members) >= 6 and k <= len(members) - 2,
                        pooling_eligible=len(members) >= 6 and len(local) >= (2*k if k in args.local2k_ks else k)
                            and len(pooled) >= k and len(members) - (3*k if k in args.local2k_ks else 2*k) >= 2,
                        local2k_eligible=k in args.local2k_ks and len(members) >= 6 and len(local) >= 2*k
                            and len(pooled) >= k and len(members) - 3*k >= 2))
            trials = make_trials(members, local, pooled, d["deployed"], args.ks, args.subsets,
                                 keyed_rng(args.seed, "subsets", name, group), args.local2k_ks,
                                 keyed_rng(args.seed, "local2k", name, group))
            trials = [t for t in trials if t[0] in args.experiments]
            if trials and (not args.max_groups or len(plans) < args.max_groups):
                plans.append((group, members, trials))
                for experiment, k, rep, condition, seeds, excluded in trials:
                    seed_log.append(dict(market=name, group=group, experiment=experiment,
                        k=k, subset=rep, condition=condition, seeds=json.dumps(seeds.tolist()),
                        excluded=json.dumps(excluded.tolist())))
        print(f"{name}: {len(plans)} groups, {sum(len(t) for _, _, t in plans)} restarts per lambda", flush=True)
        for lam in args.lambdas:
            tracing = DirectTracing(d["edges"], scores, n, lam)
            for alpha in args.alphas:
                directed = JointPPR(d["edges"], scores, n, lam, alpha)
                both = JointPPR(d["edges"], scores, n, lam, alpha, both=True)
                max_residual = 0.
                for group, members, trials in plans:
                    needed = np.unique(np.concatenate([t[4] for t in trials]))
                    basis = directed.basis(needed)
                    both_basis = both.basis(needed)
                    positions = {int(node): i for i, node in enumerate(needed)}
                    group_mask = np.zeros(n, dtype=bool)
                    group_mask[members] = True
                    for experiment, k, rep, condition, seeds, excluded in trials:
                        chosen = [positions[int(u)] for u in seeds]
                        r, residual = directed.rank(basis, chosen, seeds)
                        r_both, both_residual = both.rank(both_basis, chosen, seeds)
                        max_residual = max(max_residual, residual, both_residual)
                        eligible = np.ones(n, dtype=bool)
                        eligible[excluded] = False
                        candidates = np.flatnonzero(eligible)
                        budget = int(group_mask[candidates].sum())
                        orders = rankings(z, r, candidates)
                        orders["ppr_both"] = candidates[np.lexsort((candidates, -r_both[candidates]))]
                        orders.update(tracing.rankings(seeds, z, candidates))
                        for method, order in orders.items():
                            rows.append(dict(market=name, group=group, experiment=experiment, k=k,
                                subset=rep, condition=condition, **{"lambda": lam}, alpha=alpha, method=method,
                                group_size=len(members), n_seeds=len(seeds), n_excluded=len(excluded),
                                L=budget, candidates=len(candidates), top_5L_size=min(5*budget, len(candidates)),
                                **recovery(order, group_mask, malicious, budget)))
                    del basis, both_basis
                checks.append(dict(market=name, **{"lambda": lam}, alpha=alpha, max_l1_residual=max_residual))
                pd.DataFrame(rows).to_csv(args.output / "trials.csv", index=False)
                print(f"  lambda={lam:g}, alpha={alpha:g} complete; maximum residual {max_residual:.2g}", flush=True)
    pd.DataFrame(seed_log).to_csv(args.output / "seed_subsets.csv", index=False)
    pd.DataFrame(audits).to_csv(args.output / "eligibility.csv", index=False)
    pd.DataFrame(checks).to_csv(args.output / "convergence_checks.csv", index=False)
    if not rows:
        raise ValueError("No eligible recovery trials; descriptive outputs were saved")
    frame = pd.DataFrame(rows)
    keys = ["market", "group", "experiment", "k", "condition", "lambda", "alpha", "method"]
    group_means = frame.groupby(keys, as_index=False)[METRICS].mean()
    group_means.to_csv(args.output / "group_means.csv", index=False)
    summary, differences = group_bootstrap(group_means, args.bootstrap, args.seed)
    summary.to_csv(args.output / "summary.csv", index=False)
    differences.to_csv(args.output / "paired_differences.csv", index=False)
    tracing_tables(summary, differences, args.output)
    reviewer_contrasts(differences, args.output)
    metadata.update(status="complete", n_trial_rows=len(rows), max_l1_residual=max(c["max_l1_residual"] for c in checks))
    save_json(args.output / "metadata.json", metadata)
    print(f"Complete: {args.output}", flush=True)


def parser():
    root = Path.cwd()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=root)
    p.add_argument("--helper", type=Path, help="Detector inference helper; defaults to the project B2 script")
    p.add_argument("--weights", type=Path, default=root / "model_weights.pth")
    p.add_argument("--expected-checkpoint", default=CORRECTED_CHECKPOINT,
                   help="SHA-256 of the required frozen detector checkpoint")
    p.add_argument("--patterns", type=Path, default=root / "HI-Small_patterns.txt.txt")
    p.add_argument("--dataset", type=Path, default=root / "dataset/medium scale dataset/large_dataset_no_distribution_shift_fixed_min_max")
    p.add_argument("--seed-threshold", type=float, default=.85)
    p.add_argument("--label-weight", type=float, default=.1)
    p.add_argument("--accounts", type=Path, default=root / "dataset/HI-Small_accounts.csv")
    p.add_argument("--partition-source", type=Path, default=root / "data generation/graph_partition_without_distribution_shift_random_split_fixed_min_max.py",
                   help="Source containing the literal US bank-name list; read with ast, never executed")
    p.add_argument("--output", type=Path, required=True, help="New directory; existing results are never overwritten")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0, .1, .5, 1])
    p.add_argument("--a", type=float, default=.1)
    p.add_argument("--alphas", type=float, nargs="+", help="PPR restart probabilities; defaults to --a")
    p.add_argument("--local2k-ks", type=int, nargs="+", default=[1, 2, 3],
                   help="Pooling k values using three arms and a shared 3k exclusion")
    p.add_argument("--subsets", type=int, default=10)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score-mode", choices=["federated", "train-clamped"], default="federated")
    p.add_argument("--experiments", choices=["known", "pooling", "deployed"], nargs="+", default=["known", "pooling", "deployed"])
    p.add_argument("--markets", choices=MARKETS, nargs="+", help="Optional scope restriction; marked as partial in metadata")
    p.add_argument("--max-groups", type=int, default=0, help="Smoke test only: first N eligible groups per market; 0 means all")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if not 0 <= args.seed_threshold < 1 or not 0 <= args.label_weight <= 1:
        raise ValueError("Invalid seed settings")
    args.alphas = args.alphas or [args.a]
    if any(not np.isfinite(x) or not 0 < x < 1 for x in args.alphas) or any(
            not np.isfinite(x) or not 0 <= x <= 1 for x in args.lambdas):
        raise ValueError("Invalid PPR restart/mixing weights")
    if min(args.ks) < 1 or args.subsets < 1 or args.bootstrap < 1 or args.seed < 0 or args.max_groups < 0:
        raise ValueError("Invalid sampling settings")
    if len(set(args.ks)) != len(args.ks) or len(set(args.lambdas)) != len(args.lambdas) or len(set(args.alphas)) != len(args.alphas):
        raise ValueError("Duplicate k/lambda/alpha settings")
    if any(k not in args.ks or k not in {1, 2, 3} for k in args.local2k_ks):
        raise ValueError("local2k k values must be selected from 1, 2, 3 and included in --ks")
    run(args)
