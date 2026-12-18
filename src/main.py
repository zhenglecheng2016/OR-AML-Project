import argparse
from pathlib import Path
import hashlib
import json
import pickle
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from model import WholeModel
import numpy as np
import random
from collections import defaultdict
import math
import copy
from scipy.sparse import lil_matrix
import os
import pandas as pd
from itertools import combinations
from utils import *
import time

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def get_cluster_with_label(M, L):
    """
    Group labels according to their cluster indices.

    Args:
        M (list or array): Cluster assignment vector (ints)
        L (list or array): Label vector (same length as M)

    Returns:
        dict: {cluster_index: [list of corresponding labels]}
    """
    clusters = defaultdict(list)
    for i in range(len(M)):
        clusters[i] = L[M[i]]
    for key in clusters.keys():
        clusters[key] = (sum(clusters[key]).item(), len(clusters[key]))
    return dict(clusters)
#
# def compute_graph_supernodes(h, edge_idx, device=DEVICE):
#     """
#     Vectorized neighbor aggregation for supernode embeddings.
#     """
#     N = h.size(0)
#
#     # Build sparse adjacency matrix
#     values = torch.ones(edge_idx.size(1), device=device)
#     A = torch.sparse_coo_tensor(edge_idx, values, (N, N), device=device)
#
#     # Compute degree and normalize
#     deg = torch.sparse.sum(A, dim=1).to_dense()  # [N]
#     deg[deg == 0] = 1.0
#     D_inv = 1.0 / deg
#     h_neighbors = torch.sparse.mm(A, h)  # sum of neighbors
#     h_agg = h_neighbors * D_inv.unsqueeze(1)  # mean of neighbors
#
#     return h_agg

def compute_graph_supernodes(h, edge_idx, device=DEVICE):
    """
    Vectorized neighbor aggregation for supernode embeddings with second-order moment.

    Args:
        h: [N, D] node embeddings
        edge_idx: [2, E] edge indices (undirected)
        account_mem: [N] graph indices
        device: torch device

    Returns:
        supernode_emb: dict[graph_index] -> tensor [num_nodes_in_graph, 2*D]
        supernode_indices: dict[graph_index] -> tensor of node indices per graph
    """
    N, D = h.size()

    # Build sparse adjacency matrix
    values = torch.ones(edge_idx.size(1), device=device)
    A = torch.sparse_coo_tensor(edge_idx, values, (N, N), device=device)

    # Compute degree and normalize
    deg = torch.sparse.sum(A, dim=1).to_dense()  # [N]
    deg[deg == 0] = 1.0
    D_inv = 1.0 / deg

    # First-order moment: neighbor mean
    h_neighbors_sum = torch.sparse.mm(A, h)  # sum of neighbors
    h_mean = h_neighbors_sum * D_inv.unsqueeze(1)  # mean

    # Second-order moment: neighbor variance
    h_sq_neighbors = torch.sparse.mm(A, h ** 2)  # sum of squares
    h_var = (h_sq_neighbors * D_inv.unsqueeze(1)) - (h_mean ** 2)  # Var(X) = E[X^2] - (E[X])^2
    h_var = torch.clamp(h_var, min=0.0)  # avoid small negative numbers due to float error

    # Concatenate mean and variance
    h_agg = torch.cat([h_mean, h_var], dim=1)  # [N, 2*D]
    return h_agg


def self_consistency_loss(h_i, h_j):
    """
    h_i, h_j: (K, d) or (1, d)
    """
    return torch.mean((h_i - h_j) ** 2)

def build_supernode_index_map(idx_to_account, account_to_idx, num_graphs, device):
    index_map = {}
    for i in range(num_graphs):
        acc_i = idx_to_account[i] if i in account_to_idx else idx_to_account[i]
        acc_set_i = set(idx_to_account[i].values())
        for j in range(num_graphs):
            if i == j:
                continue
            acc_set_j = set(account_to_idx[j].keys())
            shared_accounts = acc_set_i & acc_set_j
            if len(shared_accounts) == 0:
                continue
            idx_i = torch.tensor([k for k, acc in idx_to_account[i].items() if acc in shared_accounts],
                                 dtype=torch.long, device=device)
            idx_j = torch.tensor([account_to_idx[j][acc] for acc in shared_accounts],
                                 dtype=torch.long, device=device)
            index_map[(i, j)] = (idx_i, idx_j)
    return index_map

def build_supernode_indices(account_mem, num_graphs, device):
    super_idx = {}
    for j in range(num_graphs):
        idx = torch.where(account_mem == j)[0]
        if idx.numel() > 0:
            super_idx[j] = idx.to(device)
    return super_idx


def local_train_cached(model, graph, optimizer, local_epochs=None, graph_index=0, h_list=None,
                       index_map=None, lambda_mod=0.5, lambda_sc=0.05, device=DEVICE):
    if local_epochs is None:
        local_epochs = LOCAL_EPOCHS
    model.train()
    losses = []
    edges_idx = graph.edge_idx.to(device)
    edge_attrs = graph.edge_attrs.to(device)
    labels_all = graph.label.to(device)
    train_idx = graph.train_idx.to(device)
    # account_mem = graph.account_mem.to(DEVICE)
    for _ in range(local_epochs):
        optimizer.zero_grad()
        h, y_pred = model(graph, edge_attrs)
        y_true = labels_all[train_idx].float()
        y_pred_task = y_pred[train_idx].view(-1).float()
        task_loss = model.FocalLoss(y_pred_task, y_true)
        modularity_loss, _ = model.Modularity.mincut_pool_loss_sparse(h, edges_idx.T)
        total_loss = task_loss + lambda_mod * modularity_loss
        total_loss.backward()
        optimizer.step()
        losses.append(total_loss.item())
    return float(np.mean(losses)) if losses else 0.0, h_list


def compute_type_errors(y_true, y_score, threshold=0.5):
    """
    Compute Type I and Type II error given ground-truth labels and predicted scores.
    y_true: numpy array of 0/1 labels
    y_score: numpy array of predicted probabilities/scores
    threshold: decision threshold for classifying anomaly
    Returns: type1_error, type2_error
    """
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    type1_error = fp / (fp + tn + EPS)  # false positive rate
    type2_error = fn / (fn + tp + EPS)  # false negative rate
    return type1_error, type2_error


def personalized_pagerank_sparse(W_indices, W_values, n_nodes, v, alpha_ppr=0.15, tol=1e-5, max_iter=300, device=DEVICE):
    """
    Personalized PageRank with sparse computation in PyTorch.

    Parameters
    ----------
    W_indices : torch.LongTensor
        Edge indices of adjacency matrix (2 x num_edges)
    W_values : torch.Tensor
        Edge weights corresponding to W_indices (num_edges,)
    n_nodes : int
        Number of nodes
    v : torch.Tensor
        Personalization (restart) vector (n,)
    alpha : float
        Teleport probability
    tol : float
        Convergence tolerance
    max_iter : int
        Maximum number of iterations
    device : str
        'cpu' or 'cuda'

    Returns
    -------
    score : torch.Tensor
        Final personalized PageRank scores (n,)
    cluster : list[int]
        Node indices with scores > 0.05
    """
    v = torch.tensor(v, dtype=torch.float32).to(DEVICE)
    # Create sparse adjacency matrix
    W = torch.sparse_coo_tensor(W_indices, W_values, (n_nodes, n_nodes), device=device)

    # Compute out-degree and normalize (row-wise normalization)
    deg = torch.sparse.sum(W, dim=1).to_dense()
    deg[deg == 0] = 1e-12
    inv_deg = 1.0 / deg
    norm_values = inv_deg[W_indices[0]] * W_values
    S = torch.sparse_coo_tensor(W_indices, norm_values, (n_nodes, n_nodes), device=device)

    # Initialize vectors
    r = torch.ones(n_nodes, device=device) / n_nodes
    # v = v.to(device).float()

    for _ in range(max_iter):
        # Sparse matrix multiplication: r_new = alpha * S^T @ r + (1 - alpha) * v
        r_new = (1 - alpha_ppr) * torch.sparse.mm(S.transpose(0, 1), r.unsqueeze(1)).squeeze(1) + alpha_ppr * v

        if torch.norm(r_new - r, p=1) < tol:
            break
        r = r_new

    score = r / r.sum()
    cluster = torch.where(score > 0.05)[0].tolist()
    return cluster


def label_propagation_sparse(W_indices, W_values, n_nodes, Y, alpha=0.85, tol=1e-6, max_iter=1000, device=DEVICE):
    """
    Iterative label propagation using sparse matrices in PyTorch.

    Parameters
    ----------
    W_indices : torch.LongTensor
        Edge indices of the adjacency matrix (2 x num_edges)
    W_values : torch.Tensor
        Edge weights corresponding to W_indices (num_edges,)
    n_nodes : int
        Number of nodes
    Y : torch.Tensor
        Initial label matrix (n x c), one-hot for labeled nodes, 0 for unlabeled
    alpha : float
        Propagation factor
    tol : float
        Convergence tolerance (L1 norm)
    max_iter : int
        Maximum iterations
    device : str
        'cpu' or 'cuda'

    Returns
    -------
    F : torch.Tensor
        Soft label scores (n x c)
    """
    # Create sparse adjacency matrix
    W = torch.sparse_coo_tensor(W_indices, W_values, (n_nodes, n_nodes), device=device)
    Y = Y.to(device).float().reshape(-1, 1)

    # Compute degree (sum of each row)
    deg = torch.sparse.sum(W, dim=1).to_dense()
    deg[deg == 0] = 1e-12
    inv_deg = 1.0 / deg

    # Normalize adjacency to get S = D^{-1} W
    inv_deg_values = inv_deg[W_indices[0]] * W_values
    S = torch.sparse_coo_tensor(W_indices, inv_deg_values, (n_nodes, n_nodes), device=device)

    F = Y.clone()
    for _ in range(max_iter):
        # Sparse matrix multiplication: (S @ F)
        F_new = alpha * torch.sparse.mm(S, F) + (1 - alpha) * Y

        if torch.norm(F_new - F, p=1) < tol:
            break
        F = F_new

    return F / F.max()

def is_subset(clusters, list_b):
    n = len(clusters)
    for i in range(n):
        list_a = clusters[i]
        if set(list_a).issubset(set(list_b)):
            return True
    return False

def results_to_csv(sorted_clusters, clusters, file_name='graph1'):
    # Convert dict to DataFrame
    df = pd.DataFrame([
        {"Cluster_ID": k, "Num_Anomalies": v[0], "Cluster_Size": v[1], 'cluster_idx': clusters[k]}
        for k, v in sorted_clusters.items()
    ])
    # Sort by Num_Anomalies (descending)
    df = df.sort_values(by="Num_Anomalies", ascending=False)
    # Optionally compute anomaly ratio
    df["Anomaly_Ratio"] = df["Num_Anomalies"] / df["Cluster_Size"]
    # Save to CSV
    df.to_csv("{}_cluster_results.csv".format(file_name), index=False)
    print("Saved results to cluster_results.csv")


def sparse_trans(edges_idx, N, prediction, cross_bank_label):
    edges_idx = edges_idx.cpu()
    prediction = torch.tensor(prediction).float()
    cross_bank_label = cross_bank_label.float().cpu()
    adj_values = torch.ones(edges_idx.shape[1])
    # Build malicious transaction sparse matrix
    node_malicious_values = prediction
    # Aggregate malicious scores per destination node (column sum)
    # node_malicious_vector[j] = sum_i (prediction for edge i→j)
    node_malicious_vector = torch.zeros(N)
    src, dst = edges_idx
    # node_malicious_vector.index_add_(0, dst, node_malicious_values)
    node_malicious_vector[src] = node_malicious_values
    node_malicious_vector[dst] += node_malicious_values
    # Add cross-bank information
    # node_malicious_vector = 0.6 * node_malicious_vector + cross_bank_label * 0.4
    node_malicious_vector = 0.5 * node_malicious_vector + cross_bank_label * 0.5
    node_malicious_vector = torch.clamp(node_malicious_vector, max=1.0)
    # Update transition matrix weights
    trans_matrix = adj_values + prediction
    return trans_matrix.to(DEVICE), node_malicious_vector


def sparse_high_order_trans(edges_idx, N, prediction, cross_bank_label, K=2, alpha=0.85, DEVICE="cuda"):
    """
    Construct a higher-order (k-hop) sparse transition matrix
    and node maliciousness vector.

    Args:
        edges_idx (torch.LongTensor): shape [2, E], edge indices.
        N (int): number of nodes.
        prediction (array-like): edge-level predicted probabilities.
        cross_bank_label (torch.Tensor): node-level cross-bank label.
        K (int): maximum transition order (default=2).
        alpha (float): decay factor for higher-order transitions.
        DEVICE (str): computation device.
    """
    edges_idx = edges_idx.cpu()
    prediction = torch.tensor(prediction).float()
    cross_bank_label = cross_bank_label.float()

    # Build base adjacency matrix (sparse)
    E = edges_idx.shape[1]
    adj_values = torch.ones(E)
    # base_adj = torch.sparse_coo_tensor(edges_idx, adj_values, (N, N))

    # Incorporate edge-based maliciousness into weights
    weighted_adj = torch.sparse_coo_tensor(edges_idx, adj_values + prediction, (N, N))
    # P = torch.sparse_coo_tensor(edges_idx, adj_values + prediction, (N, N))

    # Compute k-order transition matrix: P* = Σ β_k (P^k)
    # Normalize rows first (to make it stochastic)
    deg = torch.sparse.sum(weighted_adj, dim=1).to_dense() + 1e-8
    inv_deg = 1.0 / deg
    D_inv = torch.sparse_coo_tensor(
        torch.stack([torch.arange(N), torch.arange(N)]),
        inv_deg,
        (N, N)
    )
    P = torch.sparse.mm(D_inv, weighted_adj)  # normalized transition matrix

    # Combine multi-hop transitions
    trans_matrix = (1 - alpha) * P.clone()
    Pk = P.clone()
    for k in range(2, K + 1):
        Pk = torch.sparse.mm(Pk, P)
        trans_matrix += (1 - alpha) * (alpha ** (k - 1)) * Pk

    # Node malicious vector (aggregate signals)
    src, dst = edges_idx
    node_malicious_vector = torch.zeros(N)
    node_malicious_vector.index_add_(0, src, prediction)
    node_malicious_vector.index_add_(0, dst, prediction)

    # Add cross-bank info
    node_malicious_vector += cross_bank_label
    node_malicious_vector = torch.clamp(node_malicious_vector, max=1.0)

    # Return sparse transition matrix and node vector
    trans_matrix = trans_matrix.coalesce().to(DEVICE)
    return trans_matrix, node_malicious_vector


def evaluate_overall(model, clients, split="test", threshold=0.5, args=None):
    """
    Evaluate overall performance across all clients by concatenating predictions and labels.
    """
    all_preds, all_labels = [], []
    model.eval()
    seed_node_thre = 0.90
    label_prop_thre = 0.90
    hierarchical_label = {}
    account_to_idx = {}
    idx_to_account = {}
    cross_bank_pred = {}
    results = []
    with torch.no_grad():
        ## the labeled sample from other
        graph_idx = 0
        for data in clients:
            edges_idx = data.edge_idx.to(DEVICE)
            edge_attrs = data.edge_attrs.to(DEVICE)
            labels_all = data.label.cpu()
            train_idx = data.train_idx.cpu().numpy()
            # model(graph, edge_attrs, graph_index, account_mem)
            h, y_pred = model(data, edge_attrs)
            graph_idx += 1
            N = h.size(0)
            row, col = edges_idx.T.cpu()
            account_label = torch.zeros(N).long()
            account_label[row[train_idx]] = labels_all[train_idx]
            account_label[col[train_idx]] += labels_all[train_idx]
            account_label = (account_label > 0).float()
            hierarchical_label[data.name] = account_label
            account_to_idx[data.name] = data.account_to_idx
            idx_to_account[data.name] = data.idx_to_account
            if type(y_pred) != np.ndarray:
                prediction = y_pred.cpu().numpy()
            else:
                prediction = y_pred
            prediction[train_idx] = labels_all[train_idx]
            cross_bank_pred[data.name] = prediction
        graph_idx = 0
        for data in clients:
            edges_idx = data.edge_idx.T.to(DEVICE)
            edge_attrs = data.edge_attrs.to(DEVICE)
            labels_all = data.label.cpu()
            idx = data.test_idx if split == "test" else data.train_idx
            idx = idx.cpu().numpy()
            train_idx = data.train_idx.cpu().numpy()
            h, y_pred = model(data, edge_attrs)
            graph_idx += 1
            N = h.size(0)
            ## extract cross-bank label information and check if the accounts exist in the current graph.
            cross_bank_label = torch.zeros(N).float()
            # cross_bank_prediction = torch.zeros(N).float()
            for new_data in clients:
                if new_data.name != data.name:
                    new_label = hierarchical_label[new_data.name]
                    new_idx = torch.where(new_label == 1)[0]
                    overlap_node_idx = []
                    overlap_node_raw_idx = []
                    ## for each account id in "new_data", we search if this account also exist in "data"
                    for j in new_idx:
                        account_id = idx_to_account[new_data.name][j.item()]
                        if account_id in account_to_idx[data.name].keys():
                            overlap_node_idx.append(account_to_idx[data.name][account_id])
                            overlap_node_raw_idx.append(j.item())
                    ## we use addition here to avoid observed_label override by other graphs
                    cross_bank_label[overlap_node_idx] += new_label[overlap_node_raw_idx]
            cross_bank_label = (cross_bank_label > 0 ).float()
            row, col = edges_idx.cpu()
            # adj_matrix = torch.zeros(N, N)
            # adj_matrix[row, col] = 1
            account_label = torch.zeros(N).long()
            account_label[row] = labels_all
            account_label[col] += labels_all
            account_label = (account_label > 0).float()
            labels_all = labels_all.numpy()
            for iter in range(1):
                print('Iteration {}'.format(iter + 1))
                clusters = dict()
                if type(y_pred) != np.ndarray:
                    prediction = y_pred.cpu().numpy()
                else:
                    prediction = y_pred
                prediction[train_idx] = labels_all[train_idx]
                trans_matrix, node_malicious_vector = sparse_trans(edges_idx, N, prediction, cross_bank_label)
                # trans_matrix, node_malicious_vector = sparse_high_order_trans(edges_idx, N, prediction, cross_bank_label)
                ## add cross-bank label information
                # cross_bank_label = cross_bank_label.long()
                # node_malicious_vector += cross_bank_label.numpy()
                seed_node = np.where(node_malicious_vector > seed_node_thre)[0].tolist()
                count = 0
                new_edge_idx = copy.deepcopy(edges_idx)
                print('There are {} seed nodes.'.format(len(seed_node)))
                for i in range(len(seed_node)):
                    p = np.zeros_like(node_malicious_vector)
                    p[seed_node[i]] = 1
                    cluster = personalized_pagerank_sparse(edges_idx, trans_matrix, N, p, alpha_ppr=alpha_ppr)
                    if len(cluster) < 2:
                        continue
                    if not is_subset(clusters, cluster):
                        cluster_malicious_score = node_malicious_vector[cluster].sum() / (len(cluster) - 1)
                        if cluster_malicious_score > 0.5:
                            continue
                        clusters[count] = cluster
                        count += 1
                        for j, k in combinations(cluster, 2):
                            # Check if the edge (i, j) already exists
                            exists = ((new_edge_idx[0] == j) & (new_edge_idx[1] == k)).any()
                            if not exists:
                                # Stack the new edge
                                new_edge_tensor = torch.tensor([[j], [k]], dtype=torch.long, device=DEVICE)
                                new_edge_idx = torch.cat([new_edge_idx, new_edge_tensor], dim=1)
                    print('Find {} clusters when i = {}'.format(count, i))
                clusters_label = get_cluster_with_label(clusters, account_label)
                sorted_clusters = dict(sorted(clusters_label.items(), key=lambda x: x[1][0], reverse=True))

                cluster_account_list = {}
                for key, value in sorted_clusters.items():
                    if value[0] > 0 :
                        cluster_account_list[key] = list(map(lambda x: idx_to_account[data.name][x], clusters[key]))
                for key, cluster in clusters.items():
                    cluster_account_list[key] = list(map(lambda x: idx_to_account[data.name][x], cluster))
                with open(f'{data.name}.pkl', 'wb') as f:
                    pickle.dump(cluster_account_list, f)

                print(sorted_clusters)
                print('clusters: ', clusters.items())
                # results_to_csv(sorted_clusters, clusters, file_name=data.name)
                ## use label propagation sto refine y_pred
                new_values = torch.ones_like(new_edge_idx[0], dtype=torch.long, device=DEVICE)
                node_malicious_vector = label_propagation_sparse(new_edge_idx, new_values, N, torch.tensor(node_malicious_vector)).cpu().numpy()
                anomaly_idx = np.where(node_malicious_vector > label_prop_thre)[0]
                anomaly_set = set(anomaly_idx)  # Faster lookup
                # Indices in src where element is in anomaly_idx
                src_anomalous_indices = [i for i, val in enumerate(row) if val.item() in anomaly_set]
                # Indices in dst where element is in anomaly_idx
                dst_anomalous_indices = [i for i, val in enumerate(col) if val.item() in anomaly_set]
                # Merge results
                merged_indices = np.array(list(dict.fromkeys(src_anomalous_indices + dst_anomalous_indices))).reshape(-1)
                if type(y_pred) != np.ndarray:
                    y_pred = y_pred.detach().cpu().numpy()
                merged_indices = merged_indices[y_pred[merged_indices] > 0.6]
                new_src = row[merged_indices]
                new_dst = col[merged_indices]
                aaa = np.concatenate([node_malicious_vector[new_src], node_malicious_vector[new_dst]],
                                     axis=1).max(axis=1) * 0.8 + y_pred[merged_indices] * 0.2
                # y_pred[merged_indices] = aaa.reshape(-1,)
                y_pred[merged_indices] = aaa
                # y_pred[merged_indices] = (node_malicious_vector[new_src]+node_malicious_vector[new_dst])/2
            if args.save_intervene_data:
                save_for_intervention_with_lp(data, y_pred, args)
            y_pred = y_pred[idx]
            y_true = labels_all[idx]
            all_preds.append(y_pred)
            all_labels.append(y_true)
            auc = roc_auc_score(y_true, y_pred)
            ap = average_precision_score(y_true, y_pred)
            type1, type2 = compute_type_errors(y_true, y_pred, threshold=threshold)
            results.append({
                "GraphName": data.name,
                "AUC": auc,
                "AP": ap,
                "Type1": type1,
                "Type2": type2
            })
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    auc = roc_auc_score(all_labels, all_preds)
    ap = average_precision_score(all_labels, all_preds)
    type1, type2 = compute_type_errors(all_labels, all_preds, threshold=threshold)
    results.append({
        "GraphName": 'Overall',
        "AUC": auc,
        "AP": ap,
        "Type1": type1,
        "Type2": type2
    })
    pd.DataFrame(results).to_csv(Path(args.output_dir) / "evaluation_results_after_label_propagation.csv", index=False)
    return auc, ap, type1, type2

@torch.no_grad()
def evaluate_model_cached(model, data, split="test", threshold=0.5):
    model.eval()
    edge_idx = data.edge_idx.to(DEVICE)       # (E_all, 2)
    edge_attrs = data.edge_attrs.to(DEVICE)       # (E_all, F)
    labels_all = data.label.cpu().numpy()

    idx = data.test_idx if split == "test" else data.train_idx
    idx = idx.to(DEVICE)
    # model(graph, edge_attrs, graph_index, account_mem)
    _, y_pred = model(data,  edge_attrs)
    y_pred = y_pred[idx].detach().cpu().numpy()
    if y_pred.min() < -0.1 or y_pred.max() > 1.1:
        # logits -> probs
        y_pred = 1.0 / (1.0 + np.exp(-y_pred))
    y_true = labels_all[idx.cpu().numpy()]
    try:
        auc = roc_auc_score(y_true, y_pred)
        ap = average_precision_score(y_true, y_pred)
    except Exception:
        auc, ap = float("nan"), float("nan")
    type1, type2 = compute_type_errors(y_true, y_pred, threshold=threshold)
    return auc, ap, type1, type2


def federated_train(graph_datas, rounds, local_epochs, args):
    num_graphs = len(graph_datas)
    in_dim = graph_datas[0].x.shape[1]
    edge_feat_dim = graph_datas[0].edge_attrs.shape[1]
    global_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
    idx_to_account = {i: g.idx_to_account for i, g in enumerate(graph_datas)}
    account_to_idx = {i: g.account_to_idx for i, g in enumerate(graph_datas)}
    index_map = build_supernode_index_map(idx_to_account, account_to_idx, num_graphs, DEVICE)
    h_list = {i: None for i in range(num_graphs)}
    all_results = []
    start_time = time.time()
    for r in range(1, rounds):
        print(f"\n== Federated round {r} ==")
        local_states, local_sizes = [], []
        for graph_index, graph in enumerate(graph_datas):
            local_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
            local_model.load_state_dict(global_model.state_dict())
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            loss, h_list = local_train_cached(local_model, graph, optimizer, local_epochs, graph_index, h_list, index_map, lambda_mod=args.coef_graphcut)
            print(f" Client {graph.name}: loss = {loss:.4f}")
            local_states.append(local_model.state_dict())
            local_sizes.append(int(graph.train_idx.numel()))
            del local_model
            torch.cuda.empty_cache()
        # FedAvg
        total = sum(local_sizes)
        new_state = {k: sum(st[k].float()*(sz/total) for st, sz in zip(local_states, local_sizes)) for k in global_model.state_dict().keys()}
        global_model.load_state_dict(new_state)
        # torch.save(global_model.state_dict(), "./model_weights.pth")
        if r % 10 == 0:
            torch.save(global_model.state_dict(), Path(args.output_dir) / "checkpoint" / "model_weights_{}.pth".format(r))
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Saved model_weights_{r}.pth | round {r}/{rounds}",
                  flush=True)
        # Evaluation
        # print(f"\n== Evaluation after round {r} ==")
        round_results = []
        for graph in graph_datas:
            auc, ap, type1, type2 = evaluate_model_cached(global_model, graph, split="test", threshold=0.5)
            print(f" Eval {graph.name}: AUC={auc:.4f}, AP={ap:.4f}, Type1={type1:.4f}, Type2={type2:.4f}")
            round_results.append({"Round":r, "GraphName":graph.name, "AUC":auc,"AP":ap,"Type1":type1,"Type2":type2})
        all_results.extend(round_results)
        print(f" Round {r} done. Time elapsed: {time.time()-start_time:.2f}s")
    pd.DataFrame(all_results).to_csv(Path(args.output_dir) / "evaluation_results.csv", index=False)
    ## Save the final checkpoint
    torch.save(global_model.state_dict(), args.save_model_path)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Saved model_weights.pth | round {r}/{rounds}",
          flush=True)
    return global_model


def save_for_intervention_with_lp(data, prediction, args):
    train_idx = data.train_idx.cpu().numpy()
    save_data = {}
    save_data["amount"] = data.amount
    save_data["prediction"] = prediction
    save_data["label"] = data.label.cpu().numpy()
    save_data["edge_idx"] = data.edge_idx.cpu().numpy()
    save_data["train_idx"] = train_idx
    save_data["test_idx"] = data.test_idx.cpu().numpy()
    save_data['val_idx'] = data.val_idx.cpu().numpy()
    save_data['account_to_idx'] = data.account_to_idx
    save_data['idx_to_account'] = data.idx_to_account
    np.savez_compressed(str(Path(args.dataset_path) / f'{data.name}_data_for_intervention_with_LP.npz'), **save_data)


def save_for_intervention(model, clients):
    model.eval()
    # train_idx = data.train_idx.cpu().numpy()
    # save_data = {}
    with torch.no_grad():
        ## the labeled sample from other
        graph_idx = 0
        for data in clients:
            save_data = {}
            edge_attrs = data.edge_attrs.to(DEVICE)
            labels_all = data.label.cpu()
            train_idx = data.train_idx.cpu().numpy()
            h, y_pred = model(data, edge_attrs)
            graph_idx += 1
            if type(y_pred) != np.ndarray:
                prediction = y_pred.cpu().numpy()
            else:
                prediction = y_pred
            save_data["amount"] = data.amount
            save_data["prediction"] = prediction
            save_data["label"] = data.label.cpu().numpy()
            save_data["edge_idx"] = data.edge_idx.cpu().numpy()
            save_data["train_idx"] = train_idx
            save_data["test_idx"] = data.test_idx.cpu().numpy()
            save_data['val_idx'] = data.val_idx.cpu().numpy()
            save_data['account_to_idx'] = data.account_to_idx
            save_data['idx_to_account'] = data.idx_to_account
            np.savez_compressed(str(Path(args.dataset_path) / f'{data.name}_data_for_intervention.npz'), **save_data)

def main(dataset_path, args):
    print("Loading graphs...")
    graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
    set_seed(42)
    graphs = [Dataset(name, prefix=dataset_path) for name in graph_name]
    num_nodes_per_subgraph = [x.x.shape[0] for x in graphs]
    for i in range(len(graphs)):
        print(f"Number of Anomalies in Graph {i}: {graphs[i].label.sum()}")
        print(f"Number of Anomalies in training set of Graph {i}: {graphs[i].label[graphs[i].train_idx].sum()}")
    print("Start federated training ...")
    # global_model = federated_train(graphs, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS)
    trained_now = args.force_train or not os.path.exists(args.save_model_path)
    if trained_now:
        global_model = federated_train(graphs, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS, args=args)
    else:
        in_dim = graphs[0].x.shape[1]
        edge_feat_dim = graphs[0].edge_attrs.shape[1]
        global_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
        global_model.load_state_dict(torch.load(args.save_model_path, map_location=DEVICE, weights_only=True))
        round_results = []
        for graph in graphs:
            auc, ap, type1, type2 = evaluate_model_cached(global_model, graph, split="test", threshold=0.5)
            print(f" Eval {graph.name}: AUC={auc:.4f}, AP={ap:.4f}, Type1={type1:.4f}, Type2={type2:.4f}")
            round_results.append(
                {"Round": 0, "GraphName": graph.name, "AUC": auc, "AP": ap, "Type1": type1, "Type2": type2})
    global_model.eval()
    no_lp_rows, all_no_lp_scores, all_no_lp_labels = [], [], []
    with torch.no_grad():
        for graph in graphs:
            _, prediction = global_model(graph, graph.edge_attrs.to(DEVICE))
            test_idx = graph.test_idx.to(DEVICE)
            score = prediction[test_idx].detach().cpu().numpy().reshape(-1)
            if score.size and (score.min() < -0.1 or score.max() > 1.1):
                score = 1.0 / (1.0 + np.exp(-score))
            label = graph.label[test_idx].detach().cpu().numpy().reshape(-1)
            type1, type2 = compute_type_errors(label, score, threshold=0.5)
            no_lp_rows.append(dict(GraphName=graph.name, AUC=roc_auc_score(label, score),
                                   AP=average_precision_score(label, score), Type1=type1, Type2=type2))
            all_no_lp_scores.append(score)
            all_no_lp_labels.append(label)
    pooled_score = np.concatenate(all_no_lp_scores)
    pooled_label = np.concatenate(all_no_lp_labels)
    no_lp_rows.append(dict(GraphName='Overall (macro)',
                           AUC=float(np.mean([row['AUC'] for row in no_lp_rows])),
                           AP=float(np.mean([row['AP'] for row in no_lp_rows])),
                           Type1=float(np.mean([row['Type1'] for row in no_lp_rows])),
                           Type2=float(np.mean([row['Type2'] for row in no_lp_rows]))))
    type1, type2 = compute_type_errors(pooled_label, pooled_score, threshold=0.5)
    no_lp_rows.append(dict(GraphName='Overall (pooled)', AUC=roc_auc_score(pooled_label, pooled_score),
                           AP=average_precision_score(pooled_label, pooled_score), Type1=type1, Type2=type2))
    pd.DataFrame(no_lp_rows).to_csv(Path(args.output_dir) / 'detector_without_label_propagation.csv', index=False)
    if args.save_intervene_data:
        save_for_intervention(global_model, graphs)
    print("Final evaluation on clients:")
    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, graphs, split="test", threshold=0.5, args=args)
    print(f"T=0.5, TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")
    weight_path = Path(args.save_model_path)
    def file_hash(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    manifest = dict(checkpoint=str(weight_path), checkpoint_sha256=file_hash(weight_path),
                    trained_now=trained_now, dataset=str(Path(dataset_path).resolve()),
                    graph_sha256={name: file_hash(Path(dataset_path) / f'{name}_graph.npz') for name in graph_name},
                    local_epochs=args.local_epochs, fed_rounds_argument=args.fed_rounds,
                    aggregation_rounds=(args.fed_rounds - 1) if trained_now else None,
                    coef_graphcut=args.coef_graphcut, seed=42, threshold=0.5,
                    no_lp_csv='detector_without_label_propagation.csv',
                    lp_csv='evaluation_results_after_label_propagation.csv')
    (Path(args.output_dir) / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the federated edge detector.")
    parser.add_argument("--local-epochs", type=int, default=8, help="Local training epochs per federated round (default: 8).")
    parser.add_argument("--fed-rounds", type=int, default=1500, help="Federated training rounds (default: 1500).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4).")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Optimizer weight decay (default: 1e-5).")
    parser.add_argument("--eps", type=float, default=1e-8, help="Denominator stabilizer for error rates (default: 1e-8).")
    parser.add_argument("--alpha-ppr", type=float, default=0.1, help="PPR restart probability (default: 0.1).")
    parser.add_argument("--dataset_path", type=str, default='./dataset/medium_dataset_no_distribution_shift_fixed_min_max/', help='Dataset path')
    parser.add_argument("--coef_graphcut", type=float, default=0.5, help='coefficient for graph cut (default: 0.5).')
    parser.add_argument("--save_intervene_data", action="store_true", help='Whether to save the data for intervention.')
    parser.add_argument("--save_model_path", default='./model_weights.pth', help='the path to save the model.')
    parser.add_argument("--output-dir", default='./results/generated_main', help='directory for evaluation CSVs and round checkpoints')
    parser.add_argument("--force-train", action='store_true', help='train even when --save_model_path already exists')
    args = parser.parse_args()
    args.output_dir = str(Path(args.output_dir).resolve())
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / 'checkpoint').mkdir(parents=True, exist_ok=True)
    args.save_model_path = str(Path(args.save_model_path).resolve())
    Path(args.save_model_path).parent.mkdir(parents=True, exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOCAL_EPOCHS = args.local_epochs
    FED_ROUNDS = args.fed_rounds
    LR = args.lr
    WEIGHT_DECAY = args.weight_decay
    EPS = args.eps
    alpha_ppr = args.alpha_ppr
    dataset_path = args.dataset_path
    main(dataset_path, args)


# python main.py --local-epochs 8 --fed-rounds 1500 --lr 3e-4 --weight-decay 1e-5 --eps 1e-8 --alpha-ppr 0.1 --save_model_path ./chronological_model_weights.pth --dataset_path ./dataset/dataset_for_intervention/
