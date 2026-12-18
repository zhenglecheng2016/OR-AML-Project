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


def test_eval(labels, probs):
    score = {}
    with torch.no_grad():
        if torch.is_tensor(labels):
            labels = labels.cpu().numpy()
        if torch.is_tensor(probs):
            probs = probs.cpu().numpy()
        score['AUROC'] = roc_auc_score(labels, probs)
        score['AUPRC'] = average_precision_score(labels, probs)
    return score


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def feat_alignment(X, edges, dims):
    edge_src, edge_dst = edges
    num_edges = len(edge_src)

    if X.shape[1] < dims:
        transformer = GaussianRandomProjection(n_components=256, random_state=0)
        X = transformer.fit_transform(X.cpu().numpy())

    pca = PCA(n_components=dims,random_state=0)
    X_transformed = pca.fit_transform(X)
    X_transformed = torch.FloatTensor(X_transformed)

    smooth_coefficients = torch.zeros(X_transformed.shape[1])
    for k in range(X_transformed.shape[1]):
        # X_{i k}-X_{j k}, (v_i, v_j) \in Edge set
        differences = X_transformed[edge_src, k] - X_transformed[edge_dst, k]
        smooth_coefficients[k] = torch.sum(differences ** 2) / num_edges

    _, sorted_indices = torch.sort(smooth_coefficients)
    X_reordered = X_transformed[:, sorted_indices]

    return X_reordered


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

#
# class Dataset:
#     def __init__(self, dims, name='cora', prefix='./dataset/'):
#         # initiation
#         self.shot_mask = None
#         self.shot_idx = None
#         self.graph = None
#         self.x_list = None
#         self.name = name
#
#         preprocess_filename = f'{prefix}{name}_{dims}.npz'
#         if os.path.exists(preprocess_filename):
#             with np.load(preprocess_filename, allow_pickle=True) as f:
#                 data = f['data'].item()
#                 feat = f['feat']
#         else:
#             data = sio.loadmat(f"{prefix + name}.mat")
#             adj = data['Network']
#             feat = data['Attributes']
#             adj_sp = sp.csr_matrix(adj)
#             row, col = adj_sp.nonzero()
#             edge_index = torch.tensor([row, col], dtype=torch.long)
#             if name in ['Amazon', 'YelpChi']:
#                 feat = sp.lil_matrix(feat)
#                 feat = preprocess_features(feat)
#             else:
#                 feat = sp.lil_matrix(feat).toarray()
#             feat = torch.FloatTensor(feat)
#             feat = feat_alignment(feat, edge_index, dims)
#             np.savez(preprocess_filename, data=data, feat=feat)
#
#         adj = data['Network'] if 'Network' in data else data['A']
#         if name in ['YelpChi', 'Facebook']:
#             adj_norm = normalize_adj(adj)
#         else:
#             adj_norm = normalize_adj(adj + sp.eye(adj.shape[0]))
#         adj_norm = sparse_mx_to_torch_sparse_tensor(adj_norm)
#         label = data['Label'] if ('Label' in data) else data['gnd']
#
#         self.label = label
#         self.adj_norm = adj_norm
#         self.feat = feat
#         ano_labels = torch.tensor(np.squeeze(np.array(self.label)), dtype=torch.float)
#         # Create a PyTorch Geometric Data object
#         data = Data(x=torch.tensor(self.feat, dtype=torch.float),
#                     x_list=self.x_list,
#                     adj=self.adj_norm,
#                     ano_labels=ano_labels,
#                     shot_idx=self.shot_idx,
#                     shot_mask=self.shot_mask
#                     )
#         self.graph = data
#
#     def few_shot(self, shot=10):
#         y = self.graph.ano_labels
#         num_nodes = y.shape[0]
#         normal_idx = torch.where(y == 0)[0].tolist()
#         random.shuffle(normal_idx)
#         shot_idx = torch.tensor(normal_idx[:shot])
#         shot_mask = torch.zeros(num_nodes, dtype=torch.bool)
#         self.graph.shot_idx = shot_idx
#         shot_mask[shot_idx] = True
#         self.graph.shot_mask = shot_mask
#
#     def propagated(self, k):
#         x = torch.FloatTensor(self.feat).cuda()
#         h_list = [x]
#         for _ in range(k):
#             h_list.append(torch.spmm(self.adj_norm.cuda(), h_list[-1]))
#         self.graph.x_list = h_list

def load_graph(filename):
    """
    Expect graphs created by your updated build_graph() that caches negatives and splits:
      keys: adjacency, edges, edge_attrs, edge_labels, train_idx, test_idx, account_to_idx, idx_to_account
    Returns: large_graph, small_graph (the original dicts)
    """
    with np.load(filename, allow_pickle=True) as npz_file:
        # Each .npz file is itself a dict-like object
        data = {key: npz_file[key] for key in npz_file.files}
    print(f"Loaded: {filename} ({len(npz_file.files)} arrays)")
    return data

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
        self.edge_train_idx = torch.tensor(train_idx, dtype=torch.long).cuda()
        self.edge_test_idx = torch.tensor(test_idx, dtype=torch.long).cuda()
        self.edge_label = torch.tensor(labels, dtype=torch.long).cuda()
        self.x_list = x_list_new
        # self.x = torch.tensor(feat, dtype=torch.float32).cuda()
        self.x = feat.clone().cuda()
        self.edge_idx = torch.tensor(data["edges"], dtype=torch.long).cuda()
        node_label = torch.zeros(feat.shape[0])
        anomaly_edge_idx = torch.where(self.edge_label == 1)[0]
        node_label[self.edge_idx[anomaly_edge_idx, 0]] = 1
        node_label[self.edge_idx[anomaly_edge_idx, 1]] = 1
        self.label = node_label.cuda()

        train_idx = torch.cat([self.edge_idx[train_idx, 0], self.edge_idx[train_idx, 1]], dim=0)
        self.train_idx = torch.unique(train_idx, sorted=False)
        test_idx = torch.cat([self.edge_idx[test_idx, 0], self.edge_idx[test_idx, 1]], dim=0)
        self.test_idx = torch.unique(test_idx, sorted=False)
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

    def propagated(self, k):
        # x = torch.FloatTensor(feat).cuda()
        x = self.x
        edge_index = self.edge_idx.T
        num_nodes = x.shape[0]
        values = torch.ones(edge_index.size(1), device=edge_index.device)
        adj_norm = torch.sparse_coo_tensor(edge_index, values, size=(num_nodes, num_nodes)).coalesce()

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



def read_json(model, shot, json_dir):
    # Construct the filename based on the dataset name and shot
    filename = f"{json_dir}/{model}_{shot}.json"

    # Check if the file exists
    if os.path.exists(filename):
        # Read the JSON file and return the dictionary
        with open(filename, 'r') as file:
            try:
                data = json.load(file)
                return data
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON file {filename}: {e}")
                return None
    else:
        print(f"JSON file {filename} not found.")
        return None