import random
import torch
import os
from torch_geometric.data import Data
import json
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score


#
# def minmax_normalize(x, axis=0, eps=EPS):
#     """
#     Column-wise min-max normalization for numpy arrays.
#     Keeps shape and returns float32.
#     """
#     x = np.asarray(x, dtype=np.float32)
#     mn = x.min(axis=axis, keepdims=True)
#     mx = x.max(axis=axis, keepdims=True)
#     return (x - mn) / (mx - mn + eps)
#
#
# def build_pyg_data_from_graph(graph_dict, normalize_attrs=True):
#     """
#     Build a PyG Data object for message passing + attach cached edge classification sets.
#
#     Message passing graph:
#       - Uses ALL edges (pos + neg) to build structure (undirected) and node features.
#       - This prevents label leakage for edge classification.
#
#     Cached edge classification data:
#       - edges_all: (E_all, 2)   -> includes positives (label=1) and cached negatives (label=0)
#       - attrs_all: (E_all, F)
#       - labels_all: (E_all,)
#       - train_idx, test_idx
#     """
#     # ---- Cached edges (pos+neg) ----
#     # memb_idx = 1 - index
#     all_edges = np.asarray(graph_dict["edges"], dtype=np.int64)          # (E_all, 2)
#     all_attrs = np.asarray(graph_dict["edge_attrs"], dtype=np.float32)   # (E_all, F)
#     if normalize_attrs:
#         all_attrs = minmax_normalize(all_attrs, axis=0)
#     all_labels = np.asarray(graph_dict["edge_labels"], dtype=np.float32) # (E_all,)
#     train_idx = np.asarray(graph_dict["train_idx"], dtype=np.int64)
#     test_idx  = np.asarray(graph_dict["test_idx"], dtype=np.int64)
#
#     n_nodes = graph_dict["adjacency"].shape[0]
#
#     # ---- Message passing graph: use ALL edges to construct edge_index ----
#     edge_index_all = torch.tensor(all_edges.T, dtype=torch.long)  # (2, E_all)
#     edge_index_all = to_undirected(edge_index_all, num_nodes=n_nodes)
#
#     # Duplicate edge attributes for undirected edge_index
#     edge_attr_all = torch.tensor(all_attrs, dtype=torch.float)
#     edge_attr_all = torch.cat([edge_attr_all, edge_attr_all], dim=0)  # (2*E_all, F)
#
#     # ---- Build node features by aggregating all incident edge attributes (mean) ----
#     F_e = edge_attr_all.shape[1]
#     x = torch.zeros((n_nodes, F_e), dtype=torch.float)
#     counts = torch.zeros(n_nodes, dtype=torch.float)
#
#     srcs = edge_index_all[0].cpu().numpy()
#     eattrs = edge_attr_all.cpu().numpy()
#     for i in range(edge_index_all.shape[1]):
#         u = int(srcs[i])
#         x[u] += torch.tensor(eattrs[i], dtype=torch.float)
#         counts[u] += 1
#     counts = counts.unsqueeze(1)
#     counts[counts == 0] = 1.0
#     x = x / counts
#
#     # ---- Build PyG Data object ----
#     data = Data(x=x, edge_index=edge_index_all, edge_attr=edge_attr_all)
#     data.num_nodes = n_nodes
#
#     # ---- Attach cached classification tensors ----
#     data.edges_all = torch.tensor(all_edges, dtype=torch.long)      # (E_all, 2)
#     data.attrs_all = torch.tensor(all_attrs, dtype=torch.float)     # (E_all, F)
#     data.labels_all = torch.tensor(all_labels, dtype=torch.float)   # (E_all,)
#     data.train_idx = torch.tensor(train_idx, dtype=torch.long)
#     data.test_idx  = torch.tensor(test_idx, dtype=torch.long)
#     data.account_mem = torch.tensor(graph_dict['account_membership'], dtype=torch.long)
#     data.idx_to_account = graph_dict['idx_to_account']
#     data.account_to_idx = graph_dict['account_to_idx']
#     data.edges_to_idx = graph_dict['edge_txn_idx']
#     data.adj_matrix = np.int32(graph_dict["adjacency"] > 0)
#     # Quick stats
#     data.num_pos_edges = int((all_labels == 1).sum())
#     data.num_all_edges = all_edges.shape[0]
#
#     return data
#

def load_graph(filename):
    """
    Expect graphs created by your updated build_graph() that caches negatives and splits:
      keys: adjacency, edges, edge_attrs, edge_labels, train_idx, test_idx, account_to_idx, idx_to_account
    Returns: large_graph, small_graph (the original dicts)
    """
    # data_dict = {}
    # for filename in os.listdir(path):
    #     if filename.endswith('.npz'):
    #         filepath = os.path.join(path, filename)
    #         try:
    #             with np.load(filepath, allow_pickle=True) as npz_file:
    #                 # Each .npz file is itself a dict-like object
    #                 data_dict[filename] = {key: npz_file[key] for key in npz_file.files}
    #             print(f"Loaded: {filename} ({len(npz_file.files)} arrays)")
    #         except Exception as e:
    #             print(f"Error loading {filename}: {e}")
    # return data_dict
    with np.load(filename, allow_pickle=True) as npz_file:
        # Each .npz file is itself a dict-like object
        data = {key: npz_file[key] for key in npz_file.files}
    print(f"Loaded: {filename} ({len(npz_file.files)} arrays)")
    return data

def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense()

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

# def normalize_sparse_adj(adj_sparse):
#     """
#     Symmetrically normalize a sparse adjacency matrix.
#     D^(-1/2) * A * D^(-1/2)
#     """
#     adj_sparse = sp.coo_matrix(adj_sparse)
#     rowsum = np.array(adj_sparse.sum(1)).flatten()
#     d_inv_sqrt = np.power(rowsum, -0.5)
#     d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
#     D_inv_sqrt = sp.diags(d_inv_sqrt)
#     # D^(-1/2) * A * D^(-1/2)
#     return D_inv_sqrt @ adj_sparse @ D_inv_sqrt

def normalize_torch_sparse_adj(edge_index, num_nodes):
    edge_index = torch.tensor(edge_index, dtype=torch.long).T
    edge_weight = torch.ones_like(edge_index[0]).float()
    row, col = edge_index
    deg = torch.zeros(num_nodes, device=edge_weight.device)
    deg.index_add_(0, row, edge_weight)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
    norm_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    shape = (num_nodes, num_nodes)
    # return edge_index, norm_weight
    return torch.sparse_coo_tensor(edge_index, norm_weight, shape)

# def sparse_mx_to_torch_sparse_tensor(sparse_mx):
#     """Convert a scipy sparse matrix to a torch sparse tensor."""
#     sparse_mx = sparse_mx.tocoo().astype(np.float32)
#     indices = torch.from_numpy(
#         np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
#     )
#     values = torch.from_numpy(sparse_mx.data)
#     shape = torch.Size(sparse_mx.shape)
#     return torch.sparse_coo_tensor(indices, values, shape)


# def feat_alignment(X, edges, dims):
#     edge_src, edge_dst = edges
#     num_edges = len(edge_src)
#
#     if X.shape[1] < dims:
#         transformer = GaussianRandomProjection(n_components=256, random_state=0)
#         X = transformer.fit_transform(X.cpu().numpy())
#
#     pca = PCA(n_components=dims,random_state=0)
#     X_transformed = pca.fit_transform(X)
#     X_transformed = torch.FloatTensor(X_transformed)
#     return X_transformed

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    # return torch.sparse.FloatTensor(indices, values, shape)
    return torch.sparse_coo_tensor(indices, values, shape)

def minmax_normalize(x, axis=0, eps=1e-8):
    """
    Column-wise min-max normalization for numpy arrays.
    Keeps shape and returns float32.
    """
    x = np.asarray(x, dtype=np.float32)
    mn = x.min(axis=axis, keepdims=True)
    mx = x.max(axis=axis, keepdims=True)
    return (x - mn) / (mx - mn + eps)

class Dataset:
    def __init__(self, name='cora', prefix='./dataset/', normalize_attrs=True):
        # initiation
        k = 3
        data = load_graph(f"{prefix + name}_graph.npz")
        feat = data['feat'][:, :-1]
        feat = sp.lil_matrix(feat).toarray()
        feat = torch.FloatTensor(feat)
        edge_index = data["edges"]
        N = feat.shape[0]
        adj_norm = normalize_torch_sparse_adj(edge_index, N)
        x_list = self.propagated(feat, adj_norm, k=k)

        labels = data['edge_labels']
        train_idx = np.asarray(data["train_idx"], dtype=np.int64)
        test_idx = np.asarray(data["test_idx"], dtype=np.int64)
        account_mem = data['account_membership']
        x_list_new = []
        for i in range(k+1):
            x_list_new.append(torch.FloatTensor(x_list[i]).cuda())
        # ---- Build PyG Data object ----
        # graph = Data(x=feat,
        #             x_list=x_list,
        #             adj=adj_norm,
        #             # labels=labels,
        #             # train_idx=train_idx,
        #             # test_idx=test_idx
        #             )
        self.account_mem = torch.tensor(account_mem, dtype=torch.long).cuda()
        self.idx_to_account = data['idx_to_account'].item()
        self.account_to_idx = data['account_to_idx'].item()
        self.edges_to_idx = data['edge_txn_idx']
        self.edge_list = adj_norm.cuda()
        if 'val_idx' in data:
            val_idx = data['val_idx']
            self.val_idx = torch.tensor(val_idx, dtype=torch.long).cuda()
        edge_attr = np.asarray(data["edge_attrs"], dtype=np.float32)
        if 'amount' in data:
            self.amount = data['amount']
        # if np.linalg.norm(edge_attr, axis=1).mean() > 100:
        #     edge_attr = minmax_normalize(edge_attr, axis=0)
        self.edge_attrs = torch.tensor(edge_attr).cuda()  # (E_all, F)
        # self.adj_matrix = np.int32(data["adjacency"] > 0)
        self.num_pos_edges = int((labels == 1).sum())
        self.train_idx = torch.tensor(train_idx, dtype=torch.long).cuda()
        self.test_idx = torch.tensor(test_idx, dtype=torch.long).cuda()
        self.label = torch.tensor(labels, dtype=torch.long).cuda()
        self.x_list = x_list_new
        # self.x = torch.tensor(feat, dtype=torch.float32).cuda()
        self.x = feat.clone().cuda()
        self.edge_idx = torch.tensor(data["edges"], dtype=torch.long).cuda()
        self.name = name
        print(f'{name} graph, # of nodes: {len(self.account_mem)}')

    def few_shot(self, shot=10):
        y = self.graph.ano_labels
        num_nodes = y.shape[0]
        normal_idx = torch.where(y == 0)[0].tolist()
        random.shuffle(normal_idx)
        shot_idx = torch.tensor(normal_idx[:shot])
        shot_mask = torch.zeros(num_nodes, dtype=torch.bool)
        self.graph.shot_idx = shot_idx
        shot_mask[shot_idx] = True
        self.graph.shot_mask = shot_mask

    def propagated(self, feat, adj_norm, k):
        x = torch.FloatTensor(feat).cuda()
        h_list = [x]
        for _ in range(k):
            h_list.append(torch.spmm(adj_norm.cuda(), h_list[-1]))
            # h_list.append(h_list[-1])
        for i in range(k+1):
            h_list[i] = h_list[i].cpu().numpy()
        return h_list

    def dict_to_list(self, d):
        n = max(d.keys()) + 1  # assumes keys are integers starting from 0
        lst = [0] * n
        for k, v in d.items():
            lst[k] = v
        return lst

