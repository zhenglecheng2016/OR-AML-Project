import scipy.io as sio
import glob
from utils import *

def minmax_normalize(x, axis=0, eps=1e-8):
    """
    Column-wise min-max normalization for numpy arrays.
    Keeps shape and returns float32.
    """
    x = np.asarray(x, dtype=np.float32)
    mn = x.min(axis=axis, keepdims=True)
    mx = x.max(axis=axis, keepdims=True)
    return (x - mn) / (mx - mn + eps)


def task_generator(feature, l_list, ul_list, bs, device):
    feature_l = []
    label_l = []
    feature_l_qry = []
    label_l_qry = []

    for i in range(len(feature)):
        perm_l = list(range(len(l_list[i])))
        random.shuffle(perm_l)

        perm_ul = list(range(len(ul_list[i])))
        random.shuffle(perm_ul)

        # generate support set
        support_idx = np.array(l_list[i])[perm_l[:int(bs / 2)]].tolist()
        support_idx += np.array(ul_list[i])[perm_ul[:int(bs / 2)]].tolist()
        label_t = np.concatenate((np.ones(int(bs / 2)), np.zeros(int(bs / 2))))

        feature_l.append(feature[i][support_idx].to(device))
        label_l.append(torch.FloatTensor(label_t).to(device))

        # generate query set
        bs_qry = 2 * (len(l_list[i]) - int(bs / 2))
        qry_idx = np.array(l_list[i])[perm_l[-int(bs_qry / 2):]].tolist()
        qry_idx += np.array(ul_list[i])[perm_ul[-int(bs_qry / 2):]].tolist()
        label_t_qry = np.concatenate((np.ones(int(bs_qry / 2)), np.zeros(int(bs_qry / 2))))

        feature_l_qry.append(feature[i][label_t_qry].to(device))
        label_l_qry.append(torch.FloatTensor(label_t_qry).to(device))

    return feature_l, label_l, feature_l_qry, label_l_qry


def test_task_generator(feature, l_list, ul_list, bs, label, test_idx, device):
    feature_l = []
    label_l = []

    for q in range(3):
        perm_l = list(range(len(l_list)))
        random.shuffle(perm_l)

        perm_ul = list(range(len(ul_list)))
        random.shuffle(perm_ul)

        # generate support set
        support_idx = np.array(l_list)[perm_l[:int(bs / 2)]].tolist()
        support_idx += np.array(ul_list)[perm_ul[:int(bs / 2)]].tolist()
        label_t = np.concatenate((np.ones(int(bs / 2)), np.zeros(int(bs / 2))))

        feature_l.append(feature[support_idx].to(device))
        label_l.append(torch.FloatTensor(label_t).to(device))

    return feature_l, label_l, feature[test_idx].to(
        device), torch.FloatTensor(label[test_idx]).to(device)


def test_task_generator_backup(feature, l_list, ul_list, bs, label, test_idx, device):
    perm_l = list(range(len(l_list)))
    random.shuffle(perm_l)

    perm_ul = list(range(len(ul_list)))
    random.shuffle(perm_ul)

    # generate support set
    support_idx = np.array(l_list)[perm_l[:int(bs / 2)]].tolist()
    support_idx += np.array(ul_list)[perm_ul[:int(bs / 2)]].tolist()
    label_t = np.concatenate((np.ones(int(bs / 2)), np.zeros(int(bs / 2))))
    return feature[support_idx].to(device), torch.FloatTensor(label_t).to(device), feature[test_idx].to(
        device), torch.FloatTensor(label[test_idx]).to(device)


def load_yelp(file):
    # data = sio.loadmat(file)
    with open(file, "rb") as f:
        d = pickle.load(f)
    # data = d['small_graph']
    data = d['small_graph']
    # data = d['large_graph']
    from scipy.sparse import csr_matrix
    # self.adj, self.attr, self.label = csr_matrix(data['adj']), torch.tensor(data['feats']).float(), torch.tensor(data['label'].flatten(), dtype=torch.long)
    network, labels = csr_matrix(data['adjacency']), torch.tensor(data['edge_labels'].flatten(), dtype=torch.long)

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

    attributes = torch.tensor(x).float()
    return network, attributes, labels, train_idx, test_idx


def sp_matrix_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


class DataProcessor:

    def __init__(self, num_graph, degree, data_name):
        self.num_graph = num_graph  # number of auxiliary graph + 1 (target graph)
        self.degree = degree
        self.data_name = data_name
        self.feature_l, self.label_l, self.adj_l = [], [], []
        self.target, self.target_adj, self.target_feature, self.target_label= None, None, None, None
        self.target_idx_train_ano_all, self.target_idx_train_normal_all, self.target_idx_val, self.target_idx_test = None, None, None, None

        self.labeled_idx_l, self.unlabeled_idx_l = [], []
        self.target_labeled_idx, self.target_unlabeled_idx = [], []

    def data_loader(self):

        # l = ["../AML_dataset/{}.mat".format(self.data_name)]
        l = ["../../{}.pkl".format(self.data_name)]

        f_l = random.sample(l, self.num_graph)
        random.shuffle(f_l)
        for f in f_l[:-1]:
        # for f in f_l:
            adj, feature, label, train_idx, test_idx = load_yelp(f)
            adj = normalize_adjacency(adj)
            adj = sp_matrix_to_torch_sparse_tensor(adj).float()
            feature = torch.FloatTensor(feature)
            feature = sgc_precompute(feature, adj, self.degree)

            self.feature_l.append(feature)
            self.label_l.append(label)
            self.adj_l.append(adj)

        # load the target graph
        self.target = f_l[-1]
        adj, feature, label, train_idx, test_idx = load_yelp(self.target)
        adj = normalize_adjacency(adj)
        self.target_adj = sp_matrix_to_torch_sparse_tensor(adj).float()
        self.target_feature = torch.FloatTensor(feature)
        # self.target_feature = torch.from_numpy(feature)
        self.target_feature = sgc_precompute(self.target_feature, self.target_adj, self.degree)
        self.target_label = label
        import os
        # if self.data_name == "two_graphs":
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
        # elif self.data_name == "my_graph":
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
        #     if not os.path.exists("train_val_test_split_{}.mat".format(self.data_name)):
        #         # split the target graph into train/valid/test with 4/2/4
        #         idx_anomaly = np.random.permutation(np.nonzero(self.target_label == 1)[0])
        #         idx_normal = np.random.permutation(np.nonzero(self.target_label == 0)[0])
        #         data = {'idx_anomaly': idx_anomaly, 'idx_normal': idx_normal}
        #         sio.savemat("train_val_test_split_{}.mat".format(self.data_name), data)
        #     else:
        #         data = sio.loadmat("train_val_test_split_{}.mat".format(self.data_name))
        #         idx_anomaly = data['idx_anomaly'][0]
        #         idx_normal = data['idx_normal'][0]
        idx_anomaly = torch.where(label == 1)[0]
        idx_normal = torch.where(label == 0)[0]
        # split_ano = int(0.4 * len(idx_anomaly))
        # split_normal = int(0.4 * len(idx_normal))

        # self.target_idx_train_ano_all = idx_anomaly[:split_ano]
        # self.target_idx_train_normal_all = idx_normal[:split_normal]
        # self.target_idx_val = np.concatenate((idx_anomaly[split_ano:-split_ano], idx_normal[split_normal:-split_normal])).tolist()
        # self.target_idx_test = np.concatenate((idx_anomaly[-split_ano:], idx_normal[-split_normal:])).tolist()
        self.target_idx_train_ano_all = torch.where(label[train_idx] == 1)[0]
        self.target_idx_train_normal_all = torch.where(label[train_idx] == 0)[0]
        self.target_idx_val = np.concatenate((self.target_idx_train_ano_all , self.target_idx_train_normal_all)).tolist()
        self.target_idx_test = np.concatenate((torch.where(label[test_idx] == 1)[0], torch.where(label[test_idx] == 0)[0])).tolist()
        print("data loading finished.")

    def sample_anomaly(self, num_labeled_ano):

        for i in range(self.num_graph - 1):
        # for i in range(self.num_graph):
            # sampling anomalies from auxiliary graphs
            label_tmp = self.label_l[i]
            idx_anomaly = np.random.permutation(np.nonzero(label_tmp == 1)[0])
            idx_normal = np.random.permutation(np.nonzero(label_tmp == 0)[0])
            self.labeled_idx_l.append(idx_anomaly[:num_labeled_ano].tolist())
            self.unlabeled_idx_l.append(np.concatenate((idx_normal, idx_anomaly[num_labeled_ano:])).tolist())

        self.target_idx_train_ano_all = np.random.permutation(self.target_idx_train_ano_all)
        self.target_idx_train_normal_all = np.random.permutation(self.target_idx_train_normal_all)

        if num_labeled_ano <= len(self.target_idx_train_ano_all):
            self.target_labeled_idx = self.target_idx_train_ano_all[:num_labeled_ano].tolist()
            self.target_unlabeled_idx = np.concatenate((self.target_idx_train_normal_all, self.target_idx_train_ano_all[num_labeled_ano:])).tolist()

        return [self.feature_l, self.labeled_idx_l, self.unlabeled_idx_l], \
               [self.target_feature, self.target_labeled_idx, self.target_unlabeled_idx]


