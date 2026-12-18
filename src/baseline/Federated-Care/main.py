# federated_edge_pred_cached.py
import pickle
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from model import WholeModel
import numpy as np
import random

# -------------------------
# Config
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4096       # edge mini-batch size for local training (cached edges)
LOCAL_EPOCHS = 3        # lower to speed up; adjust as needed
FED_ROUNDS = 200         # lower to speed up; adjust as needed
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
        # torch.use_deterministic_algorithms(True)  # optional

def minmax_normalize(x, axis=0, eps=EPS):
    """
    Column-wise min-max normalization for numpy arrays.
    Keeps shape and returns float32.
    """
    x = np.asarray(x, dtype=np.float32)
    mn = x.min(axis=axis, keepdims=True)
    mx = x.max(axis=axis, keepdims=True)
    return (x - mn) / (mx - mn + eps)

# -------------------------
# Utilities
# -------------------------
def load_two_graphs(pickle_path="two_graphs_with_neg.pkl"):
    """
    Expect graphs created by your updated build_graph() that caches negatives and splits:
      keys: adjacency, edges, edge_attrs, edge_labels, train_idx, test_idx, account_to_idx, idx_to_account
    Returns: large_graph, small_graph (the original dicts)
    """
    with open(pickle_path, "rb") as f:
        d = pickle.load(f)
    return d["large_graph"], d["small_graph"]

def build_pyg_data_from_graph(graph_dict, normalize_attrs=True, index=0):
    """
    Build a PyG Data object for message passing + attach cached edge classification sets.

    Message passing graph:
      - Uses ALL edges (pos + neg) to build structure (undirected) and node features.
      - This prevents label leakage for edge classification.

    Cached edge classification data:
      - edges_all: (E_all, 2)   -> includes positives (label=1) and cached negatives (label=0)
      - attrs_all: (E_all, F)
      - labels_all: (E_all,)
      - train_idx, test_idx
    """
    # ---- Cached edges (pos+neg) ----
    memb_idx = 1 - index
    all_edges = np.asarray(graph_dict["edges"], dtype=np.int64)          # (E_all, 2)
    all_attrs = np.asarray(graph_dict["edge_attrs"], dtype=np.float32)   # (E_all, F)
    if normalize_attrs:
        all_attrs = minmax_normalize(all_attrs, axis=0)
    all_labels = np.asarray(graph_dict["edge_labels"], dtype=np.float32) # (E_all,)
    train_idx = np.asarray(graph_dict["train_idx"], dtype=np.int64)
    test_idx  = np.asarray(graph_dict["test_idx"], dtype=np.int64)

    n_nodes = graph_dict["adjacency"].shape[0]

    # ---- Message passing graph: use ALL edges to construct edge_index ----
    edge_index_all = torch.tensor(all_edges.T, dtype=torch.long)  # (2, E_all)
    edge_index_all = to_undirected(edge_index_all, num_nodes=n_nodes)

    # Duplicate edge attributes for undirected edge_index
    edge_attr_all = torch.tensor(all_attrs, dtype=torch.float)
    edge_attr_all = torch.cat([edge_attr_all, edge_attr_all], dim=0)  # (2*E_all, F)

    # ---- Build node features by aggregating all incident edge attributes (mean) ----
    F_e = edge_attr_all.shape[1]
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

    # ---- Build PyG Data object ----
    data = Data(x=x, edge_index=edge_index_all, edge_attr=edge_attr_all)
    data.num_nodes = n_nodes

    # ---- Attach cached classification tensors ----
    data.edges_all = torch.tensor(all_edges, dtype=torch.long)      # (E_all, 2)
    data.attrs_all = torch.tensor(all_attrs, dtype=torch.float)     # (E_all, F)
    data.labels_all = torch.tensor(all_labels, dtype=torch.float)   # (E_all,)
    data.train_idx = torch.tensor(train_idx, dtype=torch.long)
    data.test_idx  = torch.tensor(test_idx, dtype=torch.long)
    data.account_mem = torch.tensor(graph_dict['account_membership'], dtype=torch.long)
    data.idx_to_account = graph_dict['idx_to_account']
    data.account_to_idx = graph_dict['account_to_idx']
    data.edges_to_idx = graph_dict['edge_txn_idx']

    # Quick stats
    data.num_pos_edges = int((all_labels == 1).sum())
    data.num_all_edges = all_edges.shape[0]

    return data

# -------------------------
# Training / Eval helpers (cached edges)
# -------------------------
# def iterate_minibatches(idx_tensor, batch_size):
#     n = idx_tensor.numel()
#     perm = torch.randperm(n, device=idx_tensor.device)
#     for i in range(0, n, batch_size):
#         batch_ids = perm[i:i+batch_size]
#         yield idx_tensor[batch_ids]



def local_train_cached(model, data, optimizer, local_epochs=LOCAL_EPOCHS, graph_index=0, h1=None, h2=None,
                                              h2_to_account=None, account_to_h1=None):
    model.train()
    losses = []
    # Pre-move cached tensors to DEVICE for speed
    edges_all = data.edges_all.to(DEVICE)       # (E_all, 2)
    attrs_all = data.attrs_all.to(DEVICE)       # (E_all, F)
    labels_all = data.labels_all.to(DEVICE)     # (E_all,)
    account_mem = data.account_mem.to(DEVICE)
    train_idx  = data.train_idx.to(DEVICE)

    for _ in range(local_epochs):
        # for batch_idx in iterate_minibatches(train_idx, batch_size):
            # edge_pairs = edges_all[batch_idx]     # (B, 2)
            # edge_attrs = attrs_all[batch_idx]     # (B, F)
        y_true     = labels_all[train_idx]    # (B,)
        optimizer.zero_grad()
        h, y_pred = model(data, edges_all, attrs_all, graph_index, account_mem)
        y_pred = y_pred[train_idx]
        modularity_loss = model.Modularity(h, edges_all.T)
        mask = account_mem.bool()
        if graph_index == 0:
            h1 = h[mask]
        else:
            h2 = h[mask]
            ## adjust the index order of h2 to align the order of h1
            indices = torch.nonzero(mask, as_tuple=False).squeeze()
            index = np.array(list(map(lambda x: account_to_h1[h2_to_account[x]], indices.cpu().numpy())))
            final_index = np.argsort(index)
            h2 = h2[final_index]
        if h1 is not None and h2 is not None:
            consistency_loss = model.consistency_loss(h1, h2)
        else:
            consistency_loss = 0
        # ensure shape (B,) or (B,1) flattened to (B,)
        if y_pred.dim() > 1 and y_pred.size(1) == 1:
            y_pred = y_pred.view(-1)
        y_pred = y_pred.float()
        y_true = y_true.float()

        loss_fn = model.choose_bce_loss_from_preds(y_pred, y_true)
        # If using BCEWithLogitsLoss but model outputs probabilities, this still works but not ideal.
        loss = loss_fn(y_pred, y_true) + modularity_loss * 0.5 + consistency_loss * 0.2
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if h1 is not None:
            h1 = h1.detach()
        if h2 is not None:
            h2 = h2.detach()
    return float(np.mean(losses)) if losses else 0.0, h1, h2

# def compute_type_errors(y_true, y_score, threshold=0.5):
#     """
#     Compute Type I and Type II error given ground-truth labels and predicted scores.
#
#     y_true: numpy array of 0/1 labels
#     y_score: numpy array of predicted probabilities/scores
#     threshold: decision threshold for classifying anomaly
#
#     Returns: type1_error, type2_error
#     """
#     y_pred = (y_score >= threshold).astype(int)
#     tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
#
#     type1_error = fp / (fp + tn + EPS)  # false positive rate
#     type2_error = fn / (fn + tp + EPS)  # false negative rate
#
#     return type1_error, type2_error


def compute_type_errors(y_true, y_score, threshold=0.7):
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

def evaluate_overall(model, clients, split="test", threshold=0.7):
    """
    Evaluate overall performance across all clients by concatenating predictions and labels.
    """
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for c in clients:
            data = c["data"].to(DEVICE)
            edges_all = data.edges_all.to(DEVICE)
            attrs_all = data.attrs_all.to(DEVICE)
            labels_all = data.labels_all.cpu().numpy()

            idx = data.test_idx if split == "test" else data.train_idx
            idx = idx.to(DEVICE)

            h, y_pred = model(data, edges_all, attrs_all, 0)
            y_pred = y_pred[idx].detach().cpu().numpy()
            # if model returns logits, convert to probabilities safely using sigmoid if values outside [0,1]
            if y_pred.min() < -0.1 or y_pred.max() > 1.1:
                y_pred = 1.0 / (1.0 + np.exp(-y_pred))
            y_true = labels_all[idx.cpu().numpy()]

            all_preds.append(y_pred)
            all_labels.append(y_true)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    # account_to_idx = {acc: i for i, acc in enumerate(accounts)}


    try:
        auc = roc_auc_score(all_labels, all_preds)
        ap = average_precision_score(all_labels, all_preds)
    except Exception:
        auc, ap = float("nan"), float("nan")

    type1, type2 = compute_type_errors(all_labels, all_preds, threshold=threshold)
    return auc, ap, type1, type2

@torch.no_grad()
def evaluate_model_cached(model, data, split="test", threshold=0.5):
    model.eval()
    edges_all = data.edges_all.to(DEVICE)
    attrs_all = data.attrs_all.to(DEVICE)
    labels_all = data.labels_all.cpu().numpy()

    idx = data.test_idx if split == "test" else data.train_idx
    idx = idx.to(DEVICE)

    _, y_pred = model(data, edges_all[idx], attrs_all[idx])
    y_pred = y_pred.detach().cpu().numpy()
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

# -------------------------
# Federated training (uses cached edges)
# -------------------------
def federated_train(graph_datas, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS):
    in_dim = graph_datas[0]["data"].x.shape[1]
    edge_feat_dim = graph_datas[0]["data"].attrs_all.shape[1]
    global_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
    h1, h2 = None, None
    h2_to_account = graph_datas[1]["data"].idx_to_account
    account_to_h1 = graph_datas[0]["data"].account_to_idx
    for r in range(1, rounds + 1):
        local_states = []
        local_sizes = []
        local_losses = []
        print(f"\n== Federated round {r} ==")
        graph_index = 0
        for c in graph_datas:
            client_name = c["name"]
            data = c["data"].to(DEVICE)

            local_model = WholeModel(in_dim=in_dim, edge_feat_dim=edge_feat_dim).to(DEVICE)
            local_model.load_state_dict(global_model.state_dict())
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

            loss, h1, h2 = local_train_cached(local_model, data, optimizer, local_epochs=local_epochs,
                                              graph_index=graph_index, h1=h1, h2=h2, h2_to_account=h2_to_account,
                                              account_to_h1=account_to_h1)

            local_losses.append((client_name, loss))
            local_states.append(local_model.state_dict())
            # Weight FedAvg by number of training edges on this client
            local_sizes.append(int(data.train_idx.numel()))
            print(f" Client {client_name}: local loss(avg) = {loss:.4f}, train_edges = {int(data.train_idx.numel())}")

            del local_model
            torch.cuda.empty_cache()
            graph_index += 1
        # FedAvg
        total = sum(local_sizes) if sum(local_sizes) > 0 else 1
        new_state = {}
        for k in global_model.state_dict().keys():
            new_state[k] = torch.zeros_like(global_model.state_dict()[k])
            for st, sz in zip(local_states, local_sizes):
                new_state[k] += st[k].float() * (sz / total)
        global_model.load_state_dict(new_state)

        # Eval on each client (test split)
        for c in graph_datas:
            data = c["data"].to(DEVICE)
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.5)
            print(f" Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.55)
            print(f"T=0.55, Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.6)
            print(f"T=0.6, Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.65)
            print(f"T=0.65, Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.7)
            print(f"T=0.7, Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.45)
            print(f"T=0.45, Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
            auc_t, ap_t, type1, type2 = evaluate_model_cached(global_model, data, split="test", threshold=0.4)
            print(f"T=0.4, Eval {c['name']} [TEST]: AUC={auc_t:.4f}, AP={ap_t:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
    return global_model


def save_label(model, clients):
    """
        Evaluate overall performance across all clients by concatenating predictions and labels.
        """
    all_preds, all_labels = [], []
    model.eval()
    prediction = {}
    with torch.no_grad():
        for c in clients:
            data = c["data"].to(DEVICE)
            edges_all = data.edges_all.to(DEVICE)
            attrs_all = data.attrs_all.to(DEVICE)
            edges_to_idx = data.edges_to_idx
            h, y_pred = model(data, edges_all, attrs_all, 0)
            y_pred = y_pred.detach().cpu().numpy()
            # if model returns logits, convert to probabilities safely using sigmoid if values outside [0,1]
            if y_pred.min() < -0.1 or y_pred.max() > 1.1:
                y_pred = 1.0 / (1.0 + np.exp(-y_pred))

            all_preds.append(y_pred)
            for i in range(len(edges_all)):
                if edges_to_idx[i] not in prediction:
                    prediction[edges_to_idx[i]] = bool(y_pred[i] > 0.5)
                else:
                    prediction[edges_to_idx[i]] = bool(prediction[edges_to_idx[i]]) | bool(y_pred[i] > 0.5)
    pickle.dump(prediction, open("prediction.pkl", "wb"))




# -------------------------
# Main wiring
# -------------------------
def main(pickle_path="../../two_graphs.pkl"):
    print("Loading graphs...")
    g_large, g_small = load_two_graphs(pickle_path)
    set_seed(42)
    print("Converting to PyG Data...")
    data_large = build_pyg_data_from_graph(g_large, normalize_attrs=True, index=0)
    data_small = build_pyg_data_from_graph(g_small, normalize_attrs=True, index=1)

    print("Large graph: nodes", data_large.num_nodes,
          "| pos_edges", int(data_large.num_pos_edges),
          "| all_edges(train/test)", int(data_large.num_all_edges),
          "| edge_feat_dim", int(data_large.attrs_all.shape[1]))
    print("Small graph: nodes", data_small.num_nodes,
          "| pos_edges", int(data_small.num_pos_edges),
          "| all_edges(train/test)", int(data_small.num_all_edges),
          "| edge_feat_dim", int(data_small.attrs_all.shape[1]))

    clients = [
        {"name": "large", "data": data_large},
        {"name": "small", "data": data_small}
    ]

    print("Start federated training ...")
    global_model = federated_train(clients, rounds=FED_ROUNDS, local_epochs=LOCAL_EPOCHS)

    print("Final evaluation on clients:")
    auc_tr_all, ap_tr_all, type1_tr_all, type2_tr_all = evaluate_overall(global_model, clients, split="train")
    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, clients, split="test", threshold=0.5)
    save_label(global_model, clients)
    print(f"\n Overall -> TRAIN: AUC={auc_tr_all:.4f}, AP={ap_tr_all:.4f}, "
          f"Type1={type1_tr_all:.4f}, Type2={type2_tr_all:.4f} | "
          f"TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, "
          f"Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")


    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, clients, split="test", threshold=0.55)
    print(f"T=0.55, TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")
    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, clients, split="test", threshold=0.6)
    print(f"T=0.6, TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")
    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, clients, split="test", threshold=0.45)
    print(f"T=0.45, TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")
    auc_te_all, ap_te_all, type1_te_all, type2_te_all = evaluate_overall(global_model, clients, split="test", threshold=0.4)
    print(f"T=0.4, TEST: AUC={auc_te_all:.4f}, AP={ap_te_all:.4f}, Type1={type1_te_all:.4f}, Type2={type2_te_all:.4f}")

if __name__ == "__main__":
    main("../../two_graphs.pkl")

