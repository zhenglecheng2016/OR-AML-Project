"""Experiment B: detector diagnostics (B1) and label-sharing ablations (B2).

B1 reports pooled residual SD on test edges within pattern-defined groups.
A separate beta is fitted per group; ambiguous membership is excluded.
This remains an empirical proxy, not maximum entrywise noise across repeated runs.
B1 compares local training with a frozen federated checkpoint, not label sharing.

B2 holds the detector fixed and varies edge weighting and shared TRAIN labels.
Local seed evidence is mean incident-edge score; shared positive account labels
add 0.5 before clipping to [0, 1]. Each eligible seed starts a separate PPR run.
Ground truth is used only for evaluation, never to select or filter clusters.
Counts are unique accounts within each market, not cluster appearances.

Run provenance and checkpoint-only pooled/macro test AP are saved before B1.
An optional --expected_auprc gate checks pooled raw-detector AP; it does not
verify historical training settings or reproduce post-propagation metrics.
"""

import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

# ── project imports (same directory) ──────────────────────────────
from model import WholeModel
from utils import Dataset
from main import (
    local_train_cached, set_seed,
    LOCAL_EPOCHS, FED_ROUNDS, LR, WEIGHT_DECAY, alpha_ppr,
)

# ══════════════════════════════════════════════════════════════════
# CONFIG  — mirrors main.py defaults so results are comparable
# ══════════════════════════════════════════════════════════════════
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Defaults match current main.py, not necessarily the historical checkpoint.
LOCAL_ROUNDS_B1 = FED_ROUNDS
SEED_NODE_THRE = 0.98
CROSS_LABEL_WEIGHT = 0.1
# CROSS_LABEL_WEIGHT = 0.2
PPR_ALPHA = alpha_ppr
SCHEMA_VERSION = 2

GRAPH_NAMES = [
    "US bank", "Germany Bank", "France Bank",
    "Italy Bank", "Spain Bank", "China Bank", "Rest_countries",
]

OUT_DIR = "./experiment_B_group_rho_results"  # Keep historical results separate.


# ══════════════════════════════════════════════════════════════════
# SECTION 0 — shared helpers
# ══════════════════════════════════════════════════════════════════

def make_model(graphs):
    in_dim       = graphs[0].x.shape[1]
    edge_feat_dim = graphs[0].edge_attrs.shape[1]
    return WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)


def load_global_model(graphs, weights_path="./model_weights.pth"):
    """Load federated global model.  Must exist (run main.py first)."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"{weights_path} not found. "
            "Run main.py first to produce the federated model weights."
        )
    model = make_model(graphs)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE,
                                     weights_only=True))
    model.eval()
    print(f"Loaded federated model from {weights_path}")
    return model


def get_edge_predictions(model, graph):
    """Return numpy array of predicted edge scores for all edges."""
    model.eval()
    with torch.no_grad():
        edge_attrs = graph.edge_attrs.to(DEVICE)
        _, y_pred  = model(graph, edge_attrs)
        y_pred     = y_pred.cpu().numpy()
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if not np.isfinite(y_pred).all() or np.any((y_pred < 0) | (y_pred > 1)):
        raise ValueError("WholeModel must return finite probabilities in [0, 1].")
    if len(y_pred) != graph.label.numel():
        raise ValueError("Prediction and edge-label lengths differ.")
    return y_pred


# ══════════════════════════════════════════════════════════════════
# SECTION 1 — EXPERIMENT B1: measure ρ_single and ρ_cb
# ══════════════════════════════════════════════════════════════════

def train_local_only_model(graph, rounds=LOCAL_ROUNDS_B1,
                            local_epochs=LOCAL_EPOCHS):
    """
    Train a model on a single bank's data from scratch (no federation).
    This produces the single-bank edge scores whose noise scale is ρ_single.
    """
    in_dim        = graph.x.shape[1]
    edge_feat_dim = graph.edge_attrs.shape[1]
    model         = WholeModel(in_dim=in_dim,
                               edge_feat_dim=edge_feat_dim).to(DEVICE)
    optimizer     = torch.optim.Adam(model.parameters(),
                                     lr=LR, weight_decay=WEIGHT_DECAY)
    h_list_dummy  = {}   # no cross-bank h_list for local-only training

    print(f"  Training local-only model for {graph.name} "
          f"({rounds} rounds × {local_epochs} epochs) ...")
    t0 = time.time()
    for r in range(rounds):
        loss, _ = local_train_cached(
            model, graph, optimizer,
            local_epochs=local_epochs,
            graph_index=0,
            h_list=h_list_dummy,
            index_map=None,
        )
        if (r + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"    round {r+1}/{rounds}  loss={loss:.4f}  "
                  f"({elapsed:.0f}s elapsed)")
    model.eval()
    return model


def compute_rho(y_pred, y_true, mask=None):
    """Sample SD on illicit edges; not a full Assumption 1 test.

    Subtracting their fitted constant mean beta gives the same sample SD.
    Fewer than two positive observations cannot estimate dispersion.
    """
    y_pred, y_true = np.asarray(y_pred), np.asarray(y_true)
    if mask is not None:
        y_pred, y_true = y_pred[mask], y_true[mask]
    positive = y_pred[y_true == 1]
    return float(np.std(positive, ddof=1)) if positive.size >= 2 else float("nan")



def load_group_memberships(patterns_path):
    """Ground-truth attempt membership, used ONLY for B1 evaluation.

    Requires the patterns file for the SAME underlying transaction dataset.
    Account-only graph identifiers cannot resolve IDs reused across banks.
    """
    memberships, banks = {}, {}
    inside, group, members = False, -1, set()
    with open(patterns_path, encoding="utf-8-sig") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                if inside:
                    raise ValueError(f"Nested attempt at line {line_number}")
                inside, members = True, set()
                group += 1
            elif line.startswith("END LAUNDERING ATTEMPT"):
                if not inside:
                    raise ValueError(f"Unexpected attempt ending at line {line_number}")
                for account in members:
                    memberships.setdefault(account, set()).add(group)
                inside = False
            elif inside:
                row = next(csv.reader([line]))
                if len(row) != 11:
                    raise ValueError(f"Expected 11 transaction fields at line {line_number}")
                row = [x.strip() for x in row]
                label = int(row[10])
                if label not in (0, 1):
                    raise ValueError(f"Invalid label at line {line_number}")
                for bank, account in ((row[1], row[2]), (row[3], row[4])):
                    banks.setdefault(account, set()).add(str(int(bank)))
                    if label == 1:
                        members.add(account)
    if inside or not memberships:
        raise ValueError("Incomplete patterns file or no group memberships found")
    if any(len(values) > 1 for values in banks.values()):
        raise ValueError("Account IDs reused across banks: account-only matching is unsafe")
    return memberships


def match_test_groups(graph, memberships):
    """Select by shared endpoint membership, not by edge label or prediction.

    -1: no shared annotated group; -2: multiple shared groups (excluded).
    Singleton groups are excluded later because their variance is unidentified.
    """
    test = graph.test_idx.cpu().numpy()
    edges = graph.edge_idx.cpu().numpy()[test]
    groups = np.full(len(edges), -1, dtype=int)
    for i, (u, v) in enumerate(edges):
        a, b = str(graph.idx_to_account[int(u)]), str(graph.idx_to_account[int(v)])
        shared = memberships.get(a, set()) & memberships.get(b, set())
        if len(shared) == 1:
            groups[i] = next(iter(shared))
        elif len(shared) > 1:
            groups[i] = -2
    return groups


def group_residual_stats(predictions, groups):
    """rho = sqrt(sum_g sum_e (score_e-beta_g)^2 / sum_g (n_g-1)).

    Only groups with >=2 test edges enter either rho or the reported beta.
    This estimates pooled within-group dispersion, not maximum edgewise noise.
    """
    predictions, groups = np.asarray(predictions), np.asarray(groups)
    if predictions.ndim != 1 or predictions.shape != groups.shape:
        raise ValueError("Predictions and group IDs must be aligned 1-D arrays")
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite predictions")
    rows, squared_error, dof, score_sum, count = [], 0., 0, 0., 0
    for group in sorted(set(groups[groups >= 0])):
        values = predictions[groups == group]
        if len(values) < 2:
            continue
        beta = float(values.mean())
        sse = float(np.sum((values-beta)**2))
        rows.append(dict(Group=int(group), N_edges=len(values), Beta=beta,
                         Residual_SD=float(np.sqrt(sse/(len(values)-1)))))
        squared_error += sse
        dof += len(values)-1
        score_sum += float(values.sum())
        count += len(values)
    return dict(rho=float(np.sqrt(squared_error/dof)) if dof else float("nan"),
                beta=score_sum/count if count else float("nan"),
                n_edges=count, n_groups=len(rows), dof=dof, rows=rows)


def reliability_proxy(rho, beta, c0=0.5):
    if not np.isfinite(rho) or not np.isfinite(beta) or beta <= 0:
        return "undefined"
    return "passes_proxy" if rho <= c0 * beta else "fails_proxy"


def compute_beta_proxy(y_pred, y_true, mask=None):
    """
    Proxy for the within-group signal strength β.

    β̂ = mean predicted score on ground-truth illicit edges, regardless of
    predicted class. These labels are only a proxy for within-group membership.
    """
    if mask is not None:
        y_pred = y_pred[mask]
        y_true = y_true[mask]
    pos_mask = (y_true == 1)
    if pos_mask.sum() == 0:
        return float("nan")
    return float(np.mean(y_pred[pos_mask]))


def run_B1(graphs, global_model, rounds_local=LOCAL_ROUNDS_B1, memberships=None):
    """
    B1: measure ρ_single and ρ_cb for each bank on its TEST set.

    Returns a DataFrame with one row per bank.
    """
    if memberships is None:
        raise ValueError("B1 requires ground-truth group memberships")
    records, group_rows = [], []
    group_ids = {graph.name: match_test_groups(graph, memberships) for graph in graphs}
    for graph in graphs:
        check = group_residual_stats(np.zeros(len(group_ids[graph.name])), group_ids[graph.name])
        if not check["dof"]:
            raise ValueError(f"{graph.name}: no groups with >=2 matched test edges; check patterns/dataset alignment")

    for graph in graphs:
        name       = graph.name
        test_idx   = graph.test_idx.cpu().numpy()
        y_true_all = graph.label.cpu().numpy()
        y_true_test = y_true_all[test_idx]

        # ── ρ_cb: federated global model ──────────────────────────
        y_pred_cb    = get_edge_predictions(global_model, graph)
        y_pred_cb_te = y_pred_cb[test_idx]
        stats_cb = group_residual_stats(y_pred_cb_te, group_ids[name])
        rho_cb, beta_cb = stats_cb["rho"], stats_cb["beta"]

        # ── ρ_single: locally trained model ───────────────────────
        set_seed(42)
        local_model  = train_local_only_model(graph, rounds=rounds_local)
        y_pred_loc   = get_edge_predictions(local_model, graph)
        y_pred_loc_te = y_pred_loc[test_idx]
        stats_single = group_residual_stats(y_pred_loc_te, group_ids[name])
        rho_single, beta_single = stats_single["rho"], stats_single["beta"]
        for detector, stats in (("federated", stats_cb), ("local", stats_single)):
            group_rows.extend(dict(Market=name, Detector=detector, **row) for row in stats["rows"])

        # Descriptive first-inequality proxy only; c0 is illustrative.
        C0 = 0.5
        assumption1_single = reliability_proxy(rho_single, beta_single, C0)
        assumption1_cb = reliability_proxy(rho_cb, beta_cb, C0)

        # ── standard detection metrics (AUPRC, Type II) ───────────
        if np.any(y_true_test == 1):
            auprc_cb = average_precision_score(y_true_test, y_pred_cb_te)
            auprc_loc = average_precision_score(y_true_test, y_pred_loc_te)
        else:
            auprc_cb = auprc_loc = float("nan")

        records.append({
            "Market":              name,
            "Schema_version": SCHEMA_VERSION,
            "Rho_definition": "pattern_group_pooled_residual_sd",
            "N_test": len(y_true_test),
            "N_group_matched_test": int(np.sum(group_ids[name] >= 0)),
            "N_group_ambiguous_test": int(np.sum(group_ids[name] == -2)),
            "N_group_unmatched_test": int(np.sum(group_ids[name] == -1)),
            "N_rho_edges": stats_cb["n_edges"],
            "N_rho_groups": stats_cb["n_groups"],
            "Rho_degrees_of_freedom": stats_cb["dof"],
            "N_singleton_group_edges": int(np.sum(group_ids[name] >= 0)) - stats_cb["n_edges"],
            "Illicit_edge_SD_single": compute_rho(y_pred_loc_te, y_true_test),
            "Illicit_edge_SD_cb": compute_rho(y_pred_cb_te, y_true_test),
            "N_positive_test": int((y_true_test == 1).sum()),
            "MAE_single": float(np.mean(np.abs(y_pred_loc_te - y_true_test))),
            "MAE_cb": float(np.mean(np.abs(y_pred_cb_te - y_true_test))),
            "ρ_single":            round(rho_single, 4),
            "ρ_cb":                round(rho_cb,     4),
            "ρ_reduction (%)":     round(100 * (rho_single - rho_cb) / rho_single, 1) if rho_single > 0 else float("nan"),
            "β̂_single":           round(beta_single, 4),
            "β̂_cb":               round(beta_cb,     4),
            "Reliability_proxy_single":  assumption1_single,
            "Reliability_proxy_cb":      assumption1_cb,
            "AUPRC_single":        round(auprc_loc, 4),
            "AUPRC_cb":            round(auprc_cb,  4),
        })

        print(f"  {name}: ρ_single={rho_single:.4f}  ρ_cb={rho_cb:.4f}  "
              f"β̂={beta_cb:.4f}  "
              f"Reliability_proxy_single={assumption1_single}  "
              f"Reliability_proxy_cb={assumption1_cb}")

        del local_model
        torch.cuda.empty_cache()

    pd.DataFrame(group_rows).to_csv(os.path.join(OUT_DIR, "experiment_B1_group_audit.csv"), index=False)
    df = pd.DataFrame(records)
    return df


def plot_B1(df, save_path=None):
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - .175, df["ρ_single"], .35, label="Local detector")
    ax.bar(x + .175, df["ρ_cb"], .35, label="Federated detector")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Market"], rotation=20, ha="right")
    ax.set_ylabel("Pooled within-group residual SD on test edges")
    ax.set_title("B1: empirical dispersion proxy (not a full Assumption 1 test)")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def account_labels(edges, labels, n_nodes):
    """Logical OR over positive incident edges, including repeated accounts."""
    edges = np.asarray(edges, dtype=np.int64)
    labels = np.asarray(labels).reshape(-1)
    result = np.zeros(n_nodes, dtype=np.float32)
    result[np.unique(edges[labels == 1].reshape(-1))] = 1
    return result


def incident_scores(edges, scores, n_nodes):
    """Mean incident-edge probability; count a self-loop once."""
    edges = np.asarray(edges, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    src, dst = edges.T
    nonself = src != dst
    endpoints = np.concatenate((src, dst[nonself]))
    values = np.concatenate((scores, scores[nonself]))
    totals = np.bincount(endpoints, weights=values, minlength=n_nodes)
    counts = np.bincount(endpoints, minlength=n_nodes)
    return np.divide(totals, counts, out=np.zeros(n_nodes), where=counts > 0)


def _build_cross_bank_label(clients, target_graph, hierarchical_label,
                             account_to_idx, idx_to_account):
    """
    Aggregate cross-bank label signals for target_graph from all other clients.
    Mirrors the logic in evaluate_overall().
    """
    data = target_graph
    N    = data.x.shape[0]
    cross_bank_label = torch.zeros(N).float()

    for new_data in clients:
        if new_data.name == data.name:
            continue
        new_label = hierarchical_label[new_data.name]
        new_idx   = torch.where(new_label == 1)[0]
        overlap_node_idx     = []
        overlap_node_raw_idx = []
        for j in new_idx:
            account_id = idx_to_account[new_data.name][j.item()]
            if account_id in account_to_idx[data.name]:
                overlap_node_idx.append(account_to_idx[data.name][account_id])
                overlap_node_raw_idx.append(j.item())
        cross_bank_label[overlap_node_idx] += new_label[overlap_node_raw_idx]

    return (cross_bank_label > 0).float()


def _cluster_stats(clusters, account_label):
    """Count unique accounts, not repeated appearances in overlapping clusters."""
    labels = np.asarray(account_label)
    accounts = sorted({v for cluster in clusters.values() for v in cluster})
    n_malicious = int(labels[accounts].sum()) if accounts else 0
    n_empty = sum(not np.any(labels[cluster]) for cluster in clusters.values())
    return len(accounts), n_malicious, n_empty, n_malicious / max(len(accounts), 1)


def _run_ppr_variant(edges_idx, trans_matrix, node_seed_vec, N,
                     seed_node_thre=SEED_NODE_THRE):
    """One PPR per seed, using no evaluation labels.

    Redistribute dangling mass to the current seed to conserve probability.
    Retain the main pipeline's score > .05 cluster rule and restart probability.
    Remove contained clusters deterministically after processing every seed.
    """
    if N == 0:
        return {}
    edges_idx = edges_idx.to(DEVICE)
    weights = trans_matrix.to(device=DEVICE, dtype=torch.float32)
    src = edges_idx[0]
    degree = torch.zeros(N, device=DEVICE).scatter_add_(0, src, weights)
    values = weights / degree[src].clamp_min(1e-12)
    transition = torch.sparse_coo_tensor(edges_idx, values, (N, N), check_invariants=True).coalesce()
    transpose = transition.transpose(0, 1).coalesce()
    dangling = degree == 0
    candidates = set()
    for seed in np.flatnonzero(np.asarray(node_seed_vec) > seed_node_thre):
        restart = torch.zeros(N, device=DEVICE)
        restart[int(seed)] = 1
        rank = torch.full((N,), 1.0 / N, device=DEVICE)
        converged = False
        for _ in range(300):
            propagated = torch.sparse.mm(transpose, rank[:, None]).ravel()
            updated = (1 - PPR_ALPHA) * (propagated + rank[dangling].sum() * restart) + PPR_ALPHA * restart
            delta = torch.sum(torch.abs(updated - rank)).item()
            rank = updated
            if delta < 1e-5:
                converged = True
                break
        if not converged:
            warnings.warn(f"PPR did not converge for seed {seed}")
        cluster = tuple(torch.where(rank / rank.sum() > .05)[0].cpu().tolist())
        if len(cluster) >= 2:
            candidates.add(cluster)
    retained = []
    for cluster in sorted(candidates, key=lambda c: (-len(c), c)):
        if not any(set(cluster).issubset(existing) for existing in retained):
            retained.append(cluster)
    return dict(enumerate([list(c) for c in retained]))


def run_B2(graphs, global_model):
    """Matched-detector ablation: edge weighting x shared training labels.

    The unweighted/local variants are not locally trained detector baselines.
    Test labels never enter scores, seed selection, or cluster filtering.
    """
    records, hierarchical_label, account_to_idx, idx_to_account = [], {}, {}, {}
    for graph in graphs:
        train = graph.train_idx.cpu().numpy()
        edges = graph.edge_idx.cpu().numpy()
        labels = graph.label.cpu().numpy()
        hierarchical_label[graph.name] = torch.from_numpy(
            account_labels(edges[train], labels[train], graph.x.shape[0]))
        account_to_idx[graph.name] = graph.account_to_idx
        idx_to_account[graph.name] = graph.idx_to_account

    for graph in graphs:
        n = graph.x.shape[0]
        edges = graph.edge_idx.cpu().numpy()
        prediction = get_edge_predictions(global_model, graph).copy()
        train = graph.train_idx.cpu().numpy()
        prediction[train] = graph.label.cpu().numpy()[train]
        local = incident_scores(edges, prediction, n)
        shared = _build_cross_bank_label(
            graphs, graph, hierarchical_label, account_to_idx, idx_to_account).numpy()
        cross = np.clip( (1 - CROSS_LABEL_WEIGHT) * local + CROSS_LABEL_WEIGHT * shared, 0, 1)
        edge_idx = graph.edge_idx.T.to(DEVICE)
        adjacency = torch.ones(len(edges), device=DEVICE)
        # weighted = adjacency + torch.as_tensor(prediction, dtype=torch.float32, device=DEVICE)
        weighted = 0.9 * adjacency + 0.1 * torch.as_tensor(prediction, dtype=torch.float32, device=DEVICE)
        variants = {
            "vanilla": (adjacency, local), "weighted": (weighted, local),
            "vcross": (adjacency, cross), "crossbank_ppr": (weighted, cross),
        }
        # All-edge labels define descriptive node recovery, not held-out node recall.
        truth = account_labels(edges, graph.label.cpu().numpy(), n)
        for variant, (weights, seeds) in variants.items():
            clusters = _run_ppr_variant(edge_idx, weights, seeds, n)
            flagged, malicious, empty, ratio = _cluster_stats(clusters, truth)
            records.append({
                "Market": graph.name, "Variant": variant, "Schema_version": SCHEMA_VERSION,
                "N_seeds": int(np.sum(seeds > SEED_NODE_THRE)),
                "N_shared_positive_accounts": int(shared.sum()),
                "N_clusters": len(clusters), "N_accounts_flagged": flagged,
                "N_malicious": malicious, "N_empty_clusters": empty,
                "Malicious_ratio": ratio,
                "Malicious_account_recall_all_edges": malicious / truth.sum() if truth.sum() else float("nan"),
            })
            print(f"  {graph.name} | {variant}: flagged={flagged}, malicious={malicious}, ratio={ratio:.3f}")
    return pd.DataFrame(records)


def plot_B2(df, save_path=None):
    """
    Four descriptive cluster statistics across markets and variants.
    No theoretical ordering or successful validation is presumed.
    """
    VARIANT_ORDER  = ["vanilla", "weighted", "vcross", "crossbank_ppr"]
    VARIANT_LABELS = {
        "vanilla":       "Vanilla PPR",
        "weighted":      "PPR + weighted\ntransition (Â)",
        "vcross":        r"PPR + $v_{\rm cross}$",
        "crossbank_ppr": "Cross-bank PPR\n(full)",
    }
    VARIANT_COLS = {
        "vanilla":       "#4477AA",
        "weighted":      "#EE6677",
        "vcross":        "#228833",
        "crossbank_ppr": "#AA3377",
    }

    markets = df["Market"].unique().tolist()
    n_m     = len(markets)
    x       = np.arange(n_m)
    width   = 0.18

    metrics = [
        ("N_accounts_flagged", "Total accounts flagged",         "unique accounts"),
        ("N_malicious",        "True malicious accounts found",  "higher is better"),
        ("N_empty_clusters",   "Clusters with no malicious accs","lower is better"),
        ("Malicious_ratio",    "Malicious-account ratio",        "higher is better"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    for ax, (col, ylabel, guidance) in zip(axes.ravel(), metrics):
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(VARIANT_ORDER))
        for offset, variant in zip(offsets, VARIANT_ORDER):
            vals = [
                df.loc[(df["Market"] == m) & (df["Variant"] == variant),
                        col].values[0]
                for m in markets
            ]
            ax.bar(x + offset, vals, width,
                   label=VARIANT_LABELS[variant],
                   color=VARIANT_COLS[variant], alpha=0.88, edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels(markets, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{ylabel}\n({guidance})", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("B2: edge weighting and cross-bank training-label sharing", fontsize=12)
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


def plot_B2_ordering_summary(df, save_path=None):
    """
    Compact 1×4 panel summary: overall (summed across markets) for each
    statistic and variant.  Cleaner for the paper's main text.
    """
    VARIANT_ORDER  = ["vanilla", "weighted", "vcross", "crossbank_ppr"]
    VARIANT_LABELS = ["Vanilla PPR",
                      "PPR+weighted",
                      r"PPR+$v_{\rm cross}$",
                      "Cross-bank PPR"]
    VARIANT_COLS   = ["#4477AA", "#EE6677", "#228833", "#AA3377"]

    metrics = [
        ("N_accounts_flagged", "Accounts flagged\n(sum of per-market unique counts)"),
        ("N_malicious",        "Malicious accounts found\n(higher = better)"),
        ("N_empty_clusters",   "Empty clusters\n(lower = better)"),
        ("Malicious_ratio",    "Mean per-market malicious ratio\n(higher = better)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))

    for ax, (col, ylabel) in zip(axes, metrics):
        # Sum (or mean for ratio) across markets
        if col == "Malicious_ratio":
            totals = [df[df["Variant"] == v][col].mean()
                      for v in VARIANT_ORDER]
        else:
            totals = [df[df["Variant"] == v][col].sum()
                      for v in VARIANT_ORDER]

        bars = ax.bar(VARIANT_LABELS, totals, color=VARIANT_COLS,
                      alpha=0.88, edgecolor="white")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar, val in zip(bars, totals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01 * max(totals),
                    f"{val:.3f}" if col == "Malicious_ratio" else str(int(val)),
                    ha="center", va="bottom", fontsize=9)

    fig.suptitle(
        "Experiment B2 (overall summary) — IBM AML Benchmark\n"
        "Observed outcomes; no ordering imposed",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# SECTION 3 — COMBINED SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════

def build_B2_country_table(df_B2):
    """One row per market, with every B2 metric grouped by PPR variant.

    Preserve values; do not average duplicate or incomplete experiment rows.
    """
    variants = ["vanilla", "weighted", "vcross", "crossbank_ppr"]
    metrics = [column for column in df_B2.columns
               if column not in ("Market", "Variant", "Schema_version")]
    if df_B2.duplicated(["Market", "Variant"]).any():
        raise ValueError("B2 contains duplicate market/variant rows")
    if df_B2.empty or not df_B2.groupby("Market")["Variant"].agg(
            lambda values: set(values) == set(variants)).all():
        raise ValueError("Each market must have exactly the four PPR variants")
    markets = df_B2["Market"].drop_duplicates().tolist()
    wide = df_B2.pivot(index="Market", columns="Variant", values=metrics)
    ordered = [(metric, variant) for variant in variants for metric in metrics]
    wide = wide.reindex(index=markets, columns=pd.MultiIndex.from_tuples(ordered))
    wide.columns = [f"{variant}__{metric}" for metric, variant in ordered]
    return wide.reset_index()


def build_summary_table(df_B1, df_B2):
    """
    Single-table summary for the paper:
    Per market — dispersion proxies, descriptive reliability checks, then
    malicious-ratio for each PPR variant.
    """
    pivot = df_B2.pivot_table(
        index="Market", columns="Variant", values="Malicious_ratio"
    ).reset_index()

    summary = df_B1[["Market", "ρ_single", "ρ_cb",
                      "Reliability_proxy_single", "Reliability_proxy_cb",
                      "AUPRC_single", "AUPRC_cb"]].merge(pivot, on="Market")

    # Rename for paper-ready output
    summary = summary.rename(columns={
        "vanilla":       "Ratio_vanilla_PPR",
        "weighted":      "Ratio_PPR+weighted",
        "vcross":        "Ratio_PPR+vcross",
        "crossbank_ppr": "Ratio_CrossbankPPR",
    })
    return summary


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def resolve_source_file(name):
    # Experiment scripts and application modules live in different directories.
    if name.startswith("experiment_B"):
        candidates = [Path(__file__).with_name(name), PROJECT_ROOT / name]
    else:
        candidates = [PROJECT_ROOT / name, Path(__file__).with_name(name)]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot locate {name}; searched {candidates}")


def validate_checkpoint(graphs, model, dataset_path, weights_path,
                        local_rounds, expected_ap, tolerance):
    """Record identity and raw detector AP before any expensive local training."""
    rows, all_labels, all_predictions = [], [], []
    for graph in graphs:
        train, test = graph.train_idx.cpu().numpy(), graph.test_idx.cpu().numpy()
        if not len(test) or np.intersect1d(train, test).size:
            raise ValueError(f"{graph.name}: empty test set or overlapping train/test indices")
        labels = graph.label.cpu().numpy()[test]
        predictions = get_edge_predictions(model, graph)[test]
        ap = average_precision_score(labels, predictions) if np.any(labels == 1) else float("nan")
        rows.append({"Market": graph.name, "AUPRC": ap,
                     "N_test": len(test), "N_positive_test": int(labels.sum()),
                     "Train_index_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
                     "Test_index_sha256": hashlib.sha256(test.tobytes()).hexdigest()})
        all_labels.append(labels)
        all_predictions.append(predictions)
    pooled_labels = np.concatenate(all_labels)
    pooled = float(average_precision_score(pooled_labels, np.concatenate(all_predictions))) if pooled_labels.sum() else float("nan")
    macro = float(np.mean([row["AUPRC"] for row in rows]))
    checkpoint_hash = hashlib.sha256(Path(weights_path).read_bytes()).hexdigest()
    metadata = {
        "schema_version": SCHEMA_VERSION, "dataset_path": str(Path(dataset_path).resolve()),
        "weights_path": str(Path(weights_path).resolve()), "checkpoint_sha256": checkpoint_hash,
        "pooled_raw_test_AUPRC": pooled, "macro_raw_test_AUPRC": macro,
        "expected_AUPRC": expected_ap, "tolerance": tolerance,
        "seed": 42, "local_rounds": local_rounds, "local_epochs": LOCAL_EPOCHS,
        "lr": LR, "weight_decay": WEIGHT_DECAY, "ppr_alpha": PPR_ALPHA,
        "seed_threshold": SEED_NODE_THRE, "cross_label_weight": CROSS_LABEL_WEIGHT,
        "checkpoint_training_configuration": "unknown: bare state_dict",
        "local_optimizer_policy": "persistent Adam; main.py resets Adam each federated round",
        "rho_definition": "pattern_group_pooled_residual_sd; not maximum entrywise noise",
        "node_evaluation": "unique accounts, all-edge labels; descriptive, not held-out recall",
        "source_sha256": {name: hashlib.sha256(resolve_source_file(name).read_bytes()).hexdigest()
                          for name in ("experiment_B_old.py", "main.py", "model.py", "utils.py")},
    }
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "experiment_B_checkpoint_metrics.csv"), index=False)
    with open(os.path.join(OUT_DIR, "experiment_B_run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Checkpoint raw test AP: pooled={pooled:.4f}, macro={macro:.4f}")
    if expected_ap is not None and (not np.isfinite(pooled) or abs(pooled - expected_ap) > tolerance):
        raise ValueError("Checkpoint AP gate failed; B1/B2 were not run. Check configuration and checkpoint provenance.")
    warnings.warn("Checkpoint training settings are unverified; raw detector AP is not post-propagation AP.")


def main(dataset_path, weights_path="./model_weights.pth",
         skip_B1=False, local_rounds=LOCAL_ROUNDS_B1, expected_auprc=None, auprc_tolerance=0.02, patterns_path=None):

    if local_rounds < 1 or not np.isfinite(auprc_tolerance) or auprc_tolerance < 0:
        raise ValueError("local_rounds must be positive and tolerance finite/nonnegative")
    if expected_auprc is not None and not 0 <= expected_auprc <= 1:
        raise ValueError("expected_auprc must lie in [0, 1]")
    dataset_path = str(Path(dataset_path).resolve()) + os.sep
    set_seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── load graphs ───────────────────────────────────────────────
    print("Loading graphs ...")
    graphs = [Dataset(name, prefix=dataset_path) for name in GRAPH_NAMES]

    # ── load federated model ──────────────────────────────────────
    global_model = load_global_model(graphs, weights_path=weights_path)

    validate_checkpoint(graphs, global_model, dataset_path, weights_path,
                        local_rounds, expected_auprc, auprc_tolerance)

    memberships = None
    if not skip_B1:
        if patterns_path is None:
            raise ValueError("Supply --patterns_path for the SAME transaction dataset; no illicit-label fallback")
        memberships = load_group_memberships(patterns_path)
        with open(os.path.join(OUT_DIR, "experiment_B1_group_source.json"), "w") as stream:
            json.dump({"patterns_path": str(Path(patterns_path).resolve()),
                       "sha256": hashlib.sha256(Path(patterns_path).read_bytes()).hexdigest(),
                       "definition": "Both endpoints share exactly one annotated attempt; all test edge labels allowed",
                       "limitation": "Pattern membership does not identify the attempt of each repeated transaction; pooled dispersion is not repeated-run entrywise variance"}, stream, indent=2)

    # ── B1 ────────────────────────────────────────────────────────
    if not skip_B1:
        print("\n" + "="*60)
        print("  EXPERIMENT B1 — edge-score noise measurement")
        print("="*60)
        df_B1 = run_B1(graphs, global_model, rounds_local=local_rounds, memberships=memberships)
        csv_B1 = os.path.join(OUT_DIR, "experiment_B1_rho_table.csv")
        df_B1.to_csv(csv_B1, index=False)
        print(f"\nB1 table saved to {csv_B1}")
        print(df_B1.to_string(index=False))

        plot_B1(df_B1,
                save_path=os.path.join(OUT_DIR,
                                       "experiment_B1_rho_figure.png"))
    else:
        df_B1 = None
        print("B1 skipped; old tables are not reused.")

    # ── B2 ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  EXPERIMENT B2 — recovery ordering on real clusters")
    print("="*60)
    df_B2 = run_B2(graphs, global_model)
    csv_B2 = os.path.join(OUT_DIR, "experiment_B2_ordering_table.csv")
    df_B2.to_csv(csv_B2, index=False)
    print(f"\nB2 table saved to {csv_B2}")
    print(df_B2.to_string(index=False))

    # Always refresh this B2-only comparison, even when --skip_B1 is used.
    country_table = build_B2_country_table(df_B2)
    csv_country = os.path.join(OUT_DIR, "experiment_B2_by_country.csv")
    country_table.to_csv(csv_country, index=False)
    print(f"\nB2 per-country comparison saved to {csv_country}")

    plot_B2(df_B2,
            save_path=os.path.join(OUT_DIR,
                                   "experiment_B2_ordering_figure.png"))
    plot_B2_ordering_summary(
        df_B2,
        save_path=os.path.join(OUT_DIR,
                               "experiment_B2_ordering_summary.png"))

    # ── Combined table ────────────────────────────────────────────
    if df_B1 is not None:
        summary = build_summary_table(df_B1, df_B2)
        csv_sum = os.path.join(OUT_DIR, "experiment_B_summary_table.csv")
        summary.to_csv(csv_sum, index=False)
        print(f"\nCombined summary saved to {csv_sum}")
        print(summary.to_string(index=False))

    print("\n✓  Experiment B complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experiment B: IBM AML data tie-back for Theorem 4.2"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        # default="./dataset/medium scale dataset/large_dataset_chronological/",
        default="./dataset/medium scale dataset/large_dataset_no_distribution_shift_fixed_min_max/",
        help="Path to the dataset directory (same as main.py)",
    )
    parser.add_argument(
        "--weights_path",
        type=str,
        default="./model_weights.pth",
        help="Path to federated model weights produced by main.py",
    )
    parser.add_argument(
        "--skip_B1",
        action="store_true",
        help="Skip B1 local training; historical CSV files are not reused",
    )
    parser.add_argument(
        "--local_rounds",
        type=int,
        default=LOCAL_ROUNDS_B1,
        help=(
            "Number of training rounds for each local-only model in B1. "
            "Reduce for faster iteration (e.g. 100); default matches "
            "the current main.py federated round count; historical budgets require verification."
        ),
    )
    parser.add_argument("--expected_auprc", type=float, default=None,
                        help="Optional expected pooled raw-detector test AP; abort on mismatch.")
    parser.add_argument("--auprc_tolerance", type=float, default=0.02)
    parser.add_argument("--patterns_path", type=str, help="Ground-truth laundering attempts for the same dataset; required for B1", default='./HI-Small_patterns.txt.txt')
    args = parser.parse_args()
    if args.local_rounds < 1 or args.auprc_tolerance < 0:
        parser.error("local_rounds must be positive and auprc_tolerance nonnegative")
    main(
        dataset_path=args.dataset_path,
        weights_path=args.weights_path,
        skip_B1=args.skip_B1,
        local_rounds=args.local_rounds,
        expected_auprc=args.expected_auprc,
        auprc_tolerance=args.auprc_tolerance,
        patterns_path=args.patterns_path,
    )
