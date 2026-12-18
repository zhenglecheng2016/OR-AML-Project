import argparse
import numpy as np
import torch
from time import perf_counter
import networkx as nx
import random
from sklearn.metrics import roc_auc_score, average_precision_score, auc, precision_recall_curve
import scipy.sparse as sp
import scipy.io as sio
import dgl
import pickle
from torch_geometric.utils import to_undirected


def minmax_normalize(x, axis=0, eps=1e-8):
    """
    Column-wise min-max normalization for numpy arrays.
    Keeps shape and returns float32.
    """
    x = np.asarray(x, dtype=np.float32)
    mn = x.min(axis=axis, keepdims=True)
    mx = x.max(axis=axis, keepdims=True)
    return (x - mn) / (mx - mn + eps)


def sp_matrix_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor (coo format)."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape).float().to_dense()


class graph:
    def __init__(self, file, nb_pos_subs, nb_neg_subs, size_sub, device):
        self.d = file
        self.g = None
        self.subgraphs_labeled = []
        self.subgraphs_unlabeled = []
        self.nb_neg_subs = nb_neg_subs
        self.nb_pos_subs = nb_pos_subs
        self.size = size_sub
        self.adj = None
        self.attr = None
        self.label = None
        self.device = device

    def loadNProcess(self):
        # data = sio.loadmat('../AML_dataset/{}.mat'.format(self.d))
        pickle_path = '../../{}.pkl'.format(self.d)
        with open(pickle_path, "rb") as f:
            d = pickle.load(f)
        data = d['small_graph']
        # data = d['large_graph']
        from scipy.sparse import csr_matrix
        # self.adj, self.attr, self.label = csr_matrix(data['adj']), torch.tensor(data['feats']).float(), torch.tensor(data['label'].flatten(), dtype=torch.long)
        self.adj,  self.label = csr_matrix(data['adjacency']), torch.tensor(data['edge_labels'].flatten(), dtype=torch.long)

        all_edges = np.asarray(data["edges"], dtype=np.int64)  # (E_all, 2)
        all_attrs = np.asarray(data["edge_attrs"], dtype=np.float32)  # (E_all, F)
        all_attrs = minmax_normalize(all_attrs, axis=0)
        all_labels = np.asarray(data["edge_labels"], dtype=np.float32)  # (E_all,)
        train_idx = np.asarray(data["train_idx"], dtype=np.int64)
        test_idx = np.asarray(data["test_idx"], dtype=np.int64)

        n_nodes = data["adjacency"].shape[0]

        # ---- Message passing graph: use ALL edges to construct edge_index ----
        edge_index_all = torch.tensor(all_edges.T, dtype=torch.long)  # (2, E_all)
        edge_index_all = to_undirected(edge_index_all, num_nodes=n_nodes)

        # Duplicate edge attributes for undirected edge_index
        edge_attr_all = torch.tensor(all_attrs, dtype=torch.float)
        edge_attr_all = torch.cat([edge_attr_all, edge_attr_all], dim=0)  # (2*E_all, F)

        F_e = edge_attr_all.shape[1]
        n_nodes = data["adjacency"].shape[0]
        x = torch.zeros((n_nodes, F_e), dtype=torch.float)
        counts = torch.zeros(n_nodes, dtype=torch.float)

        srcs = edge_index_all[0].cpu().numpy()
        eattrs = edge_attr_all.cpu().numpy()
        for i in range(edge_index_all.shape[1]):
            u = int(srcs[i])
            x[u] += torch.tensor(eattrs[i], dtype=torch.float)
            counts[u] += 1
        counts = counts.unsqueeze(1)
        counts[counts == 0] = 1.0
        x = x / counts

        self.attr = torch.tensor(x).float()

        self.g = dgl.from_scipy(self.adj)
        self.adj = sp_matrix_to_torch_sparse_tensor(self.adj).float()

        return self
        # self.g = dgl.add_self_loop(self.g)
        # self.g.ndata['x'] = self.attr
        # self.g.ndata['y'] = self.label

    # def loadNProcess(self):
    #     data = sio.loadmat('../AML_dataset/{}.mat'.format(self.d))
    #
    #     from scipy.sparse import csr_matrix
    #     # self.adj, self.attr, self.label = data['Network'], sp_matrix_to_torch_sparse_tensor(normalize_feature(data['Attributes'])), torch.tensor(data['Label'].flatten())
    #     # self.adj, self.attr, self.label = data['Network'], sp_matrix_to_torch_sparse_tensor(data['Attributes']), torch.tensor(data['Label'].flatten())
    #     self.adj, self.attr, self.label = csr_matrix(data['adj']), torch.tensor(data['feats']).float(), torch.tensor(data['label'].flatten(), dtype=torch.long)
    #     # print(adj.count_nonzero())
    #
    #     #
    #     self.g = dgl.from_scipy(self.adj)
    #     self.adj = sp_matrix_to_torch_sparse_tensor(self.adj).float()
    #
    #     return self
    #     # self.g = dgl.add_self_loop(self.g)
    #     # self.g.ndata['x'] = self.attr
    #     # self.g.ndata['y'] = self.label

    def sample_subgraph(self, tr_r, val_r):
        import os
        # if self.d == "my_data_merged":
        #     # data = sio.loadmat("../AML_dataset/{}.mat".format(self.data_name))
        #     # data2 = sio.loadmat("../AML_dataset/my_data.mat")
        #     # mapping = data['mapping'][0]
        #     # merge_graph_idx_mapping = dict()
        #     # for i in mapping:
        #     #     merge_graph_idx_mapping[str(mapping[i])] = i
        #     # graph1 = sio.loadmat("../AML_dataset/graph1.mat")
        #     # graph2 = sio.loadmat("../AML_dataset/graph2.mat")
        #     split = sio.loadmat("../AML_dataset/my_data_split.mat")
        #     g1_nodes = split['g1_to_merged'][0]
        #     g2_nodes = split['g2_to_merged'][0]
        #     graph1 = sio.loadmat("train_val_test_split_graph1.mat")
        #     idx_anomaly1 = graph1['idx_anomaly'][0]
        #     idx_normal1 = graph1['idx_normal'][0]
        #     graph2 = sio.loadmat("train_val_test_split_graph2.mat")
        #     idx_normal2 = graph2['idx_normal'][0]
        #     idx_anomaly2 = graph2['idx_anomaly'][0]
        #     idx_normal = list(set(g1_nodes[idx_normal1]).union(g2_nodes[idx_normal2]))
        #     idx_anomaly = list(set(g1_nodes[idx_anomaly1]).union(g2_nodes[idx_anomaly2]))
        #     # for item in normal_idx_before_mapping:
        #     #     idx_normal.append()
        #     # for item in anomaly_idx_before_mapping:
        #     #     idx_anomaly.append(merge_graph_idx_mapping[int(item)])
        # elif self.d == "my_graph":
        #     # data = sio.loadmat("../AML_dataset/{}.mat".format(self.data_name))
        #     # data2 = sio.loadmat("../AML_dataset/my_data.mat")
        #     # mapping = data['mapping'][0]
        #     # merge_graph_idx_mapping = dict()
        #     # for i in mapping:
        #     #     merge_graph_idx_mapping[str(mapping[i])] = i
        #     # graph1 = sio.loadmat("../AML_dataset/graph1.mat")
        #     # graph2 = sio.loadmat("../AML_dataset/graph2.mat")
        #     split = sio.loadmat("../AML_dataset/my_data_split.mat")
        #     g1_nodes = split['g1_to_gnd'][0]
        #     g2_nodes = split['g2_to_gnd'][0]
        #     graph1 = sio.loadmat("train_val_test_split_graph1.mat")
        #     idx_anomaly1 = graph1['idx_anomaly'][0]
        #     idx_normal1 = graph1['idx_normal'][0]
        #     graph2 = sio.loadmat("train_val_test_split_graph2.mat")
        #     idx_normal2 = graph2['idx_normal'][0]
        #     idx_anomaly2 = graph2['idx_anomaly'][0]
        #     idx_normal = list(set(g1_nodes[idx_normal1]).union(g2_nodes[idx_normal2]))
        #     idx_anomaly = list(set(g1_nodes[idx_anomaly1]).union(g2_nodes[idx_anomaly2]))
        #     # for item in normal_idx_before_mapping:
        #     #     idx_normal.append()
        #     # for item in anomaly_idx_before_mapping:
        #     #     idx_anomaly.append(merge_graph_idx_mapping[int(item)])
        # else:
        #     if not os.path.exists("train_val_test_split_{}.mat".format(self.d)):
        #         # split the target graph into train/valid/test with 4/2/4
        #         idx_anomaly = np.random.permutation(np.nonzero(self.label == 1)[0])
        #         idx_normal = np.random.permutation(np.nonzero(self.label == 0)[0])
        #         data = {'idx_anomaly': idx_anomaly, 'idx_normal': idx_normal}
        #         sio.savemat("train_val_test_split_{}.mat".format(self.d), data)
        #     else:
        #         data = sio.loadmat("train_val_test_split_{}.mat".format(self.d))
        #         idx_anomaly = data['idx_anomaly'][0]
        #         idx_normal = data['idx_normal'][0]

        pickle_path = '../../{}.pkl'.format(self.d)
        with open(pickle_path, "rb") as f:
            d = pickle.load(f)
        data = d['small_graph']
        # data = d['large_graph']
        from scipy.sparse import csr_matrix
        # self.adj, self.attr, self.label = csr_matrix(data['adj']), torch.tensor(data['feats']).float(), torch.tensor(data['label'].flatten(), dtype=torch.long)
        self.adj, self.label = csr_matrix(data['adjacency']), torch.tensor(data['edge_labels'].flatten(), dtype=torch.long)
        train_idx = np.asarray(data["train_idx"], dtype=np.int64)
        test_idx = np.asarray(data["test_idx"], dtype=np.int64)
        # idx_anomaly = torch.where(self.label == 1)[0]
        # idx_normal = torch.where(self.label == 0)[0]
        # split_ano = int(0.4 * len(idx_anomaly))
        # split_normal = int(0.4 * len(idx_normal))
        idx_train_ano_all = torch.where(self.label[train_idx] == 1)[0]
        idx_train_normal_all = torch.where(self.label[train_idx] == 0)[0]
        val_mask = np.concatenate((idx_train_ano_all, idx_train_normal_all)).tolist()
        test_mask = np.concatenate(
            (torch.where(self.label[test_idx] == 1)[0], torch.where(self.label[test_idx] == 0)[0])).tolist()

        # idx_train_ano_all = idx_anomaly[:split_ano]
        # idx_train_normal_all = idx_normal[:split_normal]
        train_mask_remained = np.append(idx_train_ano_all, idx_train_normal_all)
        # val_mask = np.concatenate(
        #     (idx_anomaly[split_ano:-split_ano], idx_normal[split_normal:-split_normal])).tolist()
        # test_mask = np.concatenate((idx_anomaly[-split_ano:], idx_normal[-split_normal:])).tolist()
        idx_labeled = np.append(train_mask_remained, val_mask)
        idx_unlabeled = test_mask

        # label_tmp = np.array(self.label)
        # idx_anomaly = np.nonzero(label_tmp == 1)[0]
        # idx_normal = np.nonzero(label_tmp == 0)[0]

        # print(len(idx_anomaly), len(idx_normal))
        # idx_labeled = np.random.choice(idx_anomaly, size=self.nb_pos_subs, replace=False)
        # idx_unlabeled = np.random.choice(idx_normal, size=self.nb_neg_subs, replace=False)
        paths_pos = dgl.sampling.random_walk(self.g, idx_labeled, length=self.size)[0]
        paths_neg = dgl.sampling.random_walk(self.g, idx_unlabeled, length=self.size)[0]
        # nodes_labeled = idx_labeled
        # count = 0
        # size = 0
        for p_pos, p_neg in zip(paths_pos, paths_neg):
            tmp_pos = torch.unique(p_pos, sorted=True)
            tmp_neg = torch.unique(p_neg, sorted=True)
            if -1 in tmp_pos:
                tmp_pos = tmp_pos[1:]
            if -1 in tmp_neg:
                tmp_neg = tmp_neg[1:]
            # size += len(tmp_pos)
            idx_labeled = np.append(idx_labeled, tmp_pos)
            self.subgraphs_labeled.append(tmp_pos)
            self.subgraphs_unlabeled.append(tmp_neg)
            # print(len(tmp))
        # idx_labeled = np.unique(idx_labeled)
        # len_labeled = len(idx_labeled)
        # idx_remained = remove_values(idx_total, idx_labeled)
        # np.random.shuffle(idx_remained)
        # len_train = int(tr_r * len(idx_total)) - len_labeled
        # len_val = len_train + int(val_r * len(idx_total))
        # train_mask_remained = torch.tensor(idx_remained[:len_train])
        # val_mask = torch.tensor(idx_remained[len_train: len_val])
        # test_mask = torch.tensor(idx_remained[len_val:])
        self.g = dgl.add_self_loop(self.g)
        # print(self.subgraphs_unlabeled)
        # print("average size: ", size / self.nb_subs)
        # print(count)
        # print(len(idx_labeled) + len(train_mask_remained) + len(val_mask) + len(test_mask))
        # print(self.g.num_nodes)
        # print(idx_labeled)
        # print(type(idx_labeled))
        # print(torch.count_nonzero(self.label))
        # print(self.label[:5])
        return self.g, self.attr, self.label, self.subgraphs_labeled, self.subgraphs_unlabeled, train_mask_remained, val_mask, test_mask

def aucPerformance(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    roc_auc = roc_auc_score(y_true, y_pred)
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    auc_pr = auc(recall, precision)
    ap = average_precision_score(y_true, y_pred)
    return roc_auc, auc_pr, ap


def sgc_precompute(features, adj, degree):
    # compute S^K
    for i in range(degree):
        features = torch.spmm(adj, features)
    return features


def normalize_adjacency(adj):
    adj = adj + sp.eye(adj.shape[0])
    adj = sp.coo_matrix(adj)
    row_sum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(row_sum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt).tocoo()


def normalize_feature(feature):
    # Row-wise normalization of sparse feature matrix
    rowsum = np.array(feature.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(feature)
    return mx

