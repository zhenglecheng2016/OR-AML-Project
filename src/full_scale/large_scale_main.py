# federated_edge_pred_cached.py
import argparse
from pathlib import Path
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
LOCAL_EPOCHS = 16        # lower to speed up; adjust as needed
FED_ROUNDS = 2000         # lower to speed up; adjust as needed
LR = 3e-4
WEIGHT_DECAY = 1e-5
EPS = 1e-8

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


def local_train_cached(model, graph, optimizer, local_epochs=LOCAL_EPOCHS, graph_index=0, h_list=None, num=7,
                                              idx_to_account=None, account_to_idx=None):
    model.train()
    losses = []
    # Pre-move cached tensors to DEVICE for speed
    edges_idx = graph.edge_idx.to(DEVICE)       # (E_all, 2)
    edge_attrs = graph.edge_attrs.to(DEVICE)       # (E_all, F)
    labels_all = graph.label.to(DEVICE)     # (E_all,)
    account_mem = graph.account_mem.to(DEVICE)
    train_idx  = graph.train_idx.to(DEVICE)
    for _ in range(local_epochs):
        y_true     = labels_all[train_idx]    # (B,)
        optimizer.zero_grad()
        h, y_pred = model(graph, edge_attrs, graph_index, account_mem)
        y_pred = y_pred[train_idx]
        # modularity_loss, _ = model.Modularity.mincut_pool_loss(h, edges_idx.T)
        modularity_loss, _ = model.Modularity.mincut_pool_loss_sparse(h, edges_idx.T)

        # ## the flag used to monitor if h_list stores embeddings from all graphs.
        # flag = True
        # ## h_list[graph_index] store the embedding of the graph_index-th graph
        # h_list[graph_index] = h
        # ## the list to store the supernode embedding in the graph_index-th graph
        # stack_h = []
        # ## the list to store the supernode embedding in the i-th graph, where i != graph_index.
        # stack_h_bar = []
        #
        # for i in range(num):
        #     if h_list[i] is None:
        #         flag = False
        #         break
        ## When flag=True, it means that h_list stores embeddings from all graphs
        ## and we are ready to compute consistency loss.
        # if flag:
        #     sparse_reg = 0
        #     for i in range(num):
        #         if i != graph_index:
        #             h_list[i] = h_list[i].detach()
        #             ## find the index of the supernode
        #             indices = torch.where(account_mem == i)[0]
        #             ## add the supernode embedding in the graph_index-th graph
        #             stack_h.extend(h_list[graph_index][indices].detach() + model.virtual_node[graph_index][indices])
        #             # stack_h.extend(h_list[graph_index][indices])
        #             ## find the index order by two-step mapping
        #             index = np.array(list(map(lambda x: account_to_idx[i][idx_to_account[graph_index][x]],
        #                                       indices.cpu().numpy())))
        #             ## add the supernode embedding in the i-th graph
        #             stack_h_bar.extend(h_list[i][index])
        #             ## L21 norm to regularize the virtual node
        #             sparse_reg += torch.mean(torch.norm(model.virtual_node[graph_index][indices], dim=1))
        #     sparse_reg = sparse_reg / (num - 1)
        #     stack_h = torch.stack(stack_h)
        #     stack_h_bar = torch.stack(stack_h_bar)
        #     consistency_loss = model.consistency_loss(stack_h, stack_h_bar)
        #     consistency_loss = consistency_loss + sparse_reg * 0.01
        # else:
        consistency_loss = 0
        # ensure shape (B,) or (B,1) flattened to (B,)
        if y_pred.dim() > 1 and y_pred.size(1) == 1:
            y_pred = y_pred.view(-1)
        y_pred = y_pred.float()
        y_true = y_true.float()

        y_true, y_pred = downsample_edges(y_true, y_pred, 20)

        # loss_fn = model.choose_bce_loss_from_preds(y_pred, y_true)
        loss_fn = model.FocalLoss
        # If using BCEWithLogitsLoss but model outputs probabilities, this still works but not ideal.
        loss = loss_fn(y_pred, y_true) + modularity_loss * 0.1
        # loss = loss_fn(y_pred, y_true) + consistency_loss * 0.2
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0, h_list


def downsample_edges(y_true, y_pred, neg_pos_ratio=20):
    """
    Downsample negative samples while keeping all positives.

    Args:
        y_true: Tensor [B] binary labels
        y_pred: Tensor [B] predictions
        neg_pos_ratio: number of negatives per positive

    Returns:
        y_true_ds, y_pred_ds
    """
    pos_idx = torch.where(y_true == 1)[0]
    neg_idx = torch.where(y_true == 0)[0]

    if pos_idx.numel() == 0:
        # no positives → skip downsampling
        return y_true, y_pred

    num_pos = pos_idx.numel()
    num_neg_keep = min(neg_pos_ratio * num_pos, neg_idx.numel())

    perm = torch.randperm(neg_idx.numel(), device=y_true.device)
    neg_idx = neg_idx[perm[:num_neg_keep]]

    keep_idx = torch.cat([pos_idx, neg_idx])
    keep_idx = keep_idx[torch.randperm(keep_idx.numel(), device=y_true.device)]

    return y_true[keep_idx], y_pred[keep_idx]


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


def personalized_pagerank_sparse(W_indices, W_values, n_nodes, v, alpha=0.85, tol=1e-5, max_iter=300, device=DEVICE):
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
        r_new = alpha * torch.sparse.mm(S.transpose(0, 1), r.unsqueeze(1)).squeeze(1) + (1 - alpha) * v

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
    print("✅ Saved results to cluster_results.csv")


def sparse_trans(edges_idx, N, prediction, cross_bank_label):
    edges_idx = edges_idx.cpu()
    prediction = torch.tensor(prediction).float()
    cross_bank_label = cross_bank_label.float()
    adj_values = torch.ones(edges_idx.shape[1])
    # 1️⃣ Build malicious transaction sparse matrix
    node_malicious_values = prediction
    # 2️⃣ Aggregate malicious scores per destination node (column sum)
    # node_malicious_vector[j] = sum_i (prediction for edge i→j)
    node_malicious_vector = torch.zeros(N)
    src, dst = edges_idx
    # node_malicious_vector.index_add_(0, dst, node_malicious_values)
    node_malicious_vector[src] = node_malicious_values
    node_malicious_vector[dst] += node_malicious_values
    # 3️⃣ Add cross-bank information
    # node_malicious_vector = 0.6 * node_malicious_vector + cross_bank_label * 0.4
    node_malicious_vector = 0.5 * node_malicious_vector + cross_bank_label * 0.5
    node_malicious_vector = torch.clamp(node_malicious_vector, max=1.0)
    # 4️⃣ Update transition matrix weights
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

    # 1️⃣ Build base adjacency matrix (sparse)
    E = edges_idx.shape[1]
    adj_values = torch.ones(E)
    # base_adj = torch.sparse_coo_tensor(edges_idx, adj_values, (N, N))

    # 2️⃣ Incorporate edge-based maliciousness into weights
    weighted_adj = torch.sparse_coo_tensor(edges_idx, adj_values + prediction, (N, N))
    # P = torch.sparse_coo_tensor(edges_idx, adj_values + prediction, (N, N))

    # 3️⃣ Compute k-order transition matrix: P* = Σ β_k (P^k)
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

    # 4️⃣ Node malicious vector (aggregate signals)
    src, dst = edges_idx
    node_malicious_vector = torch.zeros(N)
    node_malicious_vector.index_add_(0, src, prediction)
    node_malicious_vector.index_add_(0, dst, prediction)

    # Add cross-bank info
    node_malicious_vector += cross_bank_label
    node_malicious_vector = torch.clamp(node_malicious_vector, max=1.0)

    # 5️⃣ Return sparse transition matrix and node vector
    trans_matrix = trans_matrix.coalesce().to(DEVICE)
    return trans_matrix, node_malicious_vector


### To do: revise the label propagation by adding the information from other sub-graphs.

def evaluate_overall(model, clients, split="test", threshold=0.5):
    """
    Evaluate overall performance across all clients by concatenating predictions and labels.
    """
    all_preds, all_labels = [], []
    model.eval()
    seed_node_thre = 0.8
    label_prop_thre = 0.8
    hierarchical_label = {}
    account_to_idx = {}
    idx_to_account = {}
    cross_bank_pred = {}
    results = []
    with torch.no_grad():
        ## the labeled sample from other
        for data in clients:
            edges_idx = data.edge_idx.to(DEVICE)
            edge_attrs = data.edge_attrs.to(DEVICE)
            labels_all = data.label.cpu()
            train_idx = data.train_idx.cpu().numpy()
            h, y_pred = model(data, edge_attrs, 0)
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
        for data in clients:
            edges_idx = data.edge_idx.T.to(DEVICE)
            edge_attrs = data.edge_attrs.to(DEVICE)
            labels_all = data.label.cpu()
            idx = data.test_idx if split == "test" else data.train_idx
            idx = idx.cpu().numpy()
            train_idx = data.train_idx.cpu().numpy()
            h, y_pred = model(data, edge_attrs, 0)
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
                    cluster = personalized_pagerank_sparse(edges_idx, trans_matrix, N, p)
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
                                new_edge_tensor = torch.tensor([[i], [j]], dtype=torch.long, device=DEVICE)
                                new_edge_idx = torch.cat([new_edge_idx, new_edge_tensor], dim=1)
                    print('Find {} clusters when i = {}'.format(count, i))
                clusters_label = get_cluster_with_label(clusters, account_label)
                sorted_clusters = dict(sorted(clusters_label.items(), key=lambda x: x[1][0], reverse=True))

                cluster_account_list = {}
                for key, value in sorted_clusters.items():
                    if value[0] > 0 :
                        cluster_account_list[key] = list(map(lambda x: idx_to_account[data.name][x], clusters[key]))
                # for key, cluster in clusters.items():
                #     cluster_account_list[key] = list(map(lambda x: idx_to_account[data.name][x], cluster))
                with open(f'{data.name}.pkl', 'wb') as f:
                    pickle.dump(cluster_account_list, f)

                print(sorted_clusters)
                print('clusters: ', clusters.items())
                results_to_csv(sorted_clusters, clusters, file_name=data.name)
                ## use label propagation to refine y_pred
                new_values = torch.ones_like(new_edge_idx[0], dtype=torch.long, device=DEVICE)
                node_malicious_vector = label_propagation_sparse(new_edge_idx, new_values, N, torch.tensor(node_malicious_vector)).cpu().numpy()
                anomaly_idx = np.where(node_malicious_vector > label_prop_thre)[0]
                anomaly_set = set(anomaly_idx)  # Faster lookup
                # Indices in src where element is in anomaly_idx
                src_anomalous_indices = [i for i, val in enumerate(row) if val in anomaly_set]
                # Indices in dst where element is in anomaly_idx
                dst_anomalous_indices = [i for i, val in enumerate(col) if val in anomaly_set]
                # Merge results
                merged_indices = list(dict.fromkeys(src_anomalous_indices + dst_anomalous_indices))
                new_src = row[merged_indices]
                new_dst = col[merged_indices]
                if type(y_pred) != np.ndarray:
                    y_pred = y_pred.detach().cpu().numpy()
                y_pred[merged_indices] = (node_malicious_vector[new_src]+node_malicious_vector[new_dst])/2 * 0.1 + y_pred[merged_indices] * 0.9
                # y_pred[merged_indices] = (node_malicious_vector[new_src]+node_malicious_vector[new_dst])/2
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
    pd.DataFrame(results).to_csv("evaluation_results_after_label_propagation.csv", index=False)
    return auc, ap, type1, type2

@torch.no_grad()
def evaluate_model_cached(model, data, split="test", threshold=0.5):
    model.eval()
    edge_idx = data.edge_idx.to(DEVICE)       # (E_all, 2)
    edge_attrs = data.edge_attrs.to(DEVICE)       # (E_all, F)
    labels_all = data.label.cpu().numpy()

    idx = data.test_idx if split == "test" else data.train_idx
    idx = idx.to(DEVICE)

    _, y_pred = model(data,  edge_attrs, edge_idx)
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

def federated_train(graph_datas, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS):
    in_dim = graph_datas[0].x.shape[1]
    edge_feat_dim = graph_datas[0].edge_attrs.shape[1]
    global_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
    h_list = {}
    idx_to_account = {}
    account_to_idx = {}
    for i, c in enumerate(graph_datas):
        idx_to_account[i] = c.idx_to_account
        account_to_idx[i] = c.account_to_idx
        h_list[i] = None
    start_time = time.time()
    for r in range(1, rounds + 1):
        local_states = []
        local_sizes = []
        local_losses = []
        client_weights = []
        print(f"\n== Federated round {r} ==")
        graph_index = 0
        for c in graph_datas:
            client_name = c.name
            local_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim, h_list=h_list).to(DEVICE)
            local_model.load_state_dict(global_model.state_dict())
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            loss, h_list = local_train_cached(local_model, c, optimizer, local_epochs=local_epochs, num=len(graph_datas),
                                              graph_index=graph_index, h_list=h_list, idx_to_account=idx_to_account,
                                              account_to_idx=account_to_idx)
            client_weights.append(local_model.state_dict())
            local_losses.append((client_name, loss))
            local_states.append(local_model.state_dict())
            # Weight FedAvg by number of training edges on this client
            local_sizes.append(int(c.train_idx.numel()))
            print(f" Client {client_name}: local loss(avg) = {loss:.4f}, train_edges = {int(c.train_idx.numel())}")
            del local_model
            torch.cuda.empty_cache()
            graph_index += 1
        # FedAvg
        print(f'Total Loss: {sum([item[1] for item in local_losses])}, Training time: {time.time() - start_time}')
        total = sum(local_sizes) if sum(local_sizes) > 0 else 1
        new_state = {}
        for k in global_model.state_dict().keys():
            new_state[k] = torch.zeros_like(global_model.state_dict()[k])
            for st, sz in zip(local_states, local_sizes):
                new_state[k] += st[k].float() * (sz / total)
        global_model.load_state_dict(new_state)
        torch.save(global_model.state_dict(), "./large_scale_model_weights.pth")
        # Eval on each client (test split)
        results = []
        for c in graph_datas:
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, c, split="test", threshold=0.5)
            print(f" Eval {c.name} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            results.append({
                "GraphName": c.name,
                "AUC": auc_t,
                "AP": ap_t,
                "Type1": type1,
                "Type2": type2
            })
    pd.DataFrame(results).to_csv("evaluation_results.csv", index=False)
    return global_model


def save_for_intervention(model, clients):
    model.eval()

    with torch.no_grad():
        ## the labeled sample from other
        for data in clients:
            save_data = {}
            edge_attrs = data.edge_attrs.to(DEVICE)
            labels_all = data.label.cpu()
            train_idx = data.train_idx.cpu().numpy()
            h, y_pred = model(data, edge_attrs, 0)
            if type(y_pred) != np.ndarray:
                prediction = y_pred.cpu().numpy()
            else:
                prediction = y_pred
            # prediction[train_idx] = labels_all[train_idx]
            # cross_bank_pred[data.name] = prediction
            save_data["amount"] = data.amount
            save_data["prediction"] = prediction
            save_data["label"] = data.label.cpu().numpy()
            save_data["edge_idx"] = data.edge_idx.cpu().numpy()
            save_data["train_idx"] = train_idx
            save_data["test_idx"] = data.test_idx.cpu().numpy()
            save_data['val_idx'] = data.val_idx.cpu().numpy()
            save_data['account_to_idx'] = data.account_to_idx
            save_data['idx_to_account'] = data.idx_to_account
            # edge_pairs = data.edge_idx.T
            # src = edge_pairs[0, :]
            # dst = edge_pairs[1, :]
            # z = torch.cat([h[src], h[dst] - h[src], edge_attrs], dim=1)
            # save_data['edge_emb'] = z.cpu().numpy()
            np.savez_compressed(f'../dataset/large_scale_{data.name}_data_for_intervention.npz', **save_data)

def main(dataset_path, weights_path):
    print("Loading graphs...")
    graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
    set_seed(42)
    graphs = [Dataset(name, prefix=dataset_path) for name in graph_name]
    for i in range(len(graphs)):
        print(f"Number of Anomalies in Graph {i}: {graphs[i].label.sum()}")
        print(f"Number of Anomalies in training set of Graph {i}: {graphs[i].label[graphs[i].train_idx].sum()}")
    print("Start federated training ...")
    # global_model = federated_train(graphs, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS)
    if not os.path.exists(weights_path):
        global_model = federated_train(graphs, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS)
    else:
        in_dim = graphs[0].x.shape[1]
        edge_feat_dim = graphs[0].edge_attrs.shape[1]
        global_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
        global_model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
        # global_model = federated_train(graphs, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS)


    #  Eval US bank [TEST]: AUC=0.9478, AP=0.2374 Type1=0.0112, Type2=0.5496
    #  Eval Germany Bank [TEST]: AUC=0.9531, AP=0.2271 Type1=0.0097, Type2=0.6005
    #  Eval France Bank [TEST]: AUC=0.9533, AP=0.1923 Type1=0.0087, Type2=0.6561
    #  Eval Italy Bank [TEST]: AUC=0.9501, AP=0.1516 Type1=0.0078, Type2=0.7251
    #  Eval Spain Bank [TEST]: AUC=0.9505, AP=0.1627 Type1=0.0074, Type2=0.7051
    #  Eval China Bank [TEST]: AUC=0.9575, AP=0.1807 Type1=0.0080, Type2=0.6857
    #  Eval Rest_countries [TEST]: AUC=0.9408, AP=0.1082 Type1=0.0105, Type2=0.6787

    # save_for_intervention(global_model, graphs)
    print("Final evaluation on clients:")
    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, graphs, split="test", threshold=0.5)
    print(f"T=0.5, TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path('./data/full_graphs'))
    parser.add_argument('--weights', type=Path, default=Path('./data/checkpoints/large_scale_model_weights.pth'))
    args = parser.parse_args()
    main(str(args.dataset.resolve()) + os.sep, str(args.weights.resolve()))
