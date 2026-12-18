# train_detection_fed.py
"""
Edge-level money-laundering detection (extended with simple FedAvg for MLP):

- Classical ML: LogisticRegression, SVC, RandomForest (kept as before)
- Deep MLP: 3-layer MLP on transaction features (now supports federated training)
- Deep GNN: unchanged (requires PyG)
"""
import os
import copy
import random
from typing import List
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import  roc_auc_score, confusion_matrix, average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from federated_mlp_utils import *

# local utils import (keeps your compute_type_errors etc if present there)
# from utils import *   # keep if you have other helper functions
# But we will redefine compute_type_errors below to be self-contained.

# Optional: PyTorch Geometric for GNN (unchanged)
try:
    import torch_geometric
    from torch_geometric.data import Data as GeoData
    from torch_geometric.nn import GCNConv, global_mean_pool
    from torch_geometric.loader import DataLoader as GeoDataLoader
    has_pyg = True
except Exception:
    has_pyg = False

import argparse
from pathlib import Path

# ----------------------------
# Utilities & Seed
# ----------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def compute_type_errors(y_true, y_score, threshold=0.5, EPS=1e-8):
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    type1_error = fp / (fp + tn + EPS)
    type2_error = fn / (fn + tp + EPS)
    return type1_error, type2_error

def input_data_conversion(node_attr, edge_idx, edge_attrs, train_idx, test_idx, label):
    src = edge_idx[:, 0]
    dst = edge_idx[:, 1]
    z = torch.cat([node_attr[src], node_attr[dst] - node_attr[src], edge_attrs], dim=1)
    X_train = z[train_idx]
    X_test = z[test_idx]
    y_train = label[train_idx]
    y_test = label[test_idx]
    return X_train, X_test, y_train, y_test

# ----------------------------
# Data loading (kept from original)
# ----------------------------
def load_data(transactions_csv='transactions.csv', nodes_csv=None):
    tx = pd.read_csv(transactions_csv)
    if 'is_laundering' not in tx.columns:
        raise ValueError("transactions CSV must contain 'is_laundering' column (0/1).")

    if nodes_csv and os.path.exists(nodes_csv):
        nodes = pd.read_csv(nodes_csv)
    else:
        src_agg = tx.groupby('src_account').agg(
            src_out_count=('src_account', 'size'),
            src_out_amount=('amount', 'sum'),
            src_out_mean_amt=('amount', 'mean')
        ).rename_axis('account').reset_index()
        dst_agg = tx.groupby('dst_account').agg(
            dst_in_count=('dst_account', 'size'),
            dst_in_amount=('amount', 'sum'),
            dst_in_mean_amt=('amount', 'mean')
        ).rename_axis('account').reset_index()

        # Merge carefully
        nodes = pd.merge(src_agg, dst_agg, left_on='account', right_on='account', how='outer')
        nodes = nodes.fillna(0)
        if 'account' not in nodes.columns:
            accounts = pd.Index(pd.concat([tx['src_account'], tx['dst_account']]).unique())
            nodes = pd.DataFrame({'account': accounts})
    return tx, nodes

# ----------------------------
# Tabular preprocessing (kept)
# ----------------------------
def prepare_tabular_features(tx: pd.DataFrame, feature_columns: List[str], scaler=None):
    X = tx[feature_columns].copy()
    y = tx['is_laundering'].astype(int).values

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler() if scaler is None else scaler)
        ]), numeric_cols))
    if categorical_cols:
        transformers.append(('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
        ]), categorical_cols))

    if transformers:
        preproc = ColumnTransformer(transformers)
        X_proc = preproc.fit_transform(X)
    else:
        X_proc = X.values

    return X_proc, y, preproc

# ----------------------------
# PyTorch Dataset & MLP
# ----------------------------
class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class MLP3(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc3(x))
        return x

    def FocalLoss(self, p, targets, alpha=0.94, gamma=2.0, reduction='mean'):
        p = torch.clamp(p, 1e-6, 1 - 1e-6)
        loss_pos = -alpha * (1 - p) ** gamma * targets * torch.log(p)
        loss_neg = -(1 - alpha) * p ** gamma * (1 - targets) * torch.log(1 - p)
        loss = loss_pos + loss_neg
        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        return loss

# ----------------------------
# Training helpers
# ----------------------------
def train_local_mlp(model, train_loader, local_epochs=1, lr=1e-3, device='cpu', verbose=False):
    """
    Train model on client's local data for 'local_epochs'. Returns number of samples trained.
    Returns: trained model (in-place), n_samples
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = model.FocalLoss  # bound method

    n_samples = 0
    for epoch in range(1, local_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for Xb, yb in train_loader:
            Xb = Xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            y_pred = model(Xb)
            loss = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * Xb.size(0)
            n_samples += Xb.size(0)
        if verbose:
            avg_loss = epoch_loss / len(train_loader.dataset)
            print(f"  Local epoch {epoch}/{local_epochs} | loss={avg_loss:.4f}")
    return model, len(train_loader.dataset)

def evaluate_model_on_loader(model, data_loader, device='cpu'):
    model.eval()
    ys, yps = [], []
    with torch.no_grad():
        for Xb, yb in data_loader:
            Xb = Xb.to(device)
            yp = model(Xb).cpu().numpy()
            ys.append(yb.numpy())
            yps.append(yp)
    y_tr = np.vstack(ys).ravel()
    y_p = np.vstack(yps).ravel()
    roc = roc_auc_score(y_tr, y_p) if len(np.unique(y_tr)) > 1 else float('nan')
    ap = average_precision_score(y_tr, y_p) if len(np.unique(y_tr)) > 1 else float('nan')
    type1, type2 = compute_type_errors(y_tr, y_p, threshold=0.5)
    return {'roc': roc, 'ap': ap, 'type1': type1, 'type2': type2, 'y_true': y_tr, 'y_score': y_p}

# ----------------------------
# Federated helpers (FedAvg)
# ----------------------------
def get_model_params(model):
    return {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}

def set_model_params(model, param_dict, device='cpu'):
    model.load_state_dict({k: v.to(device) for k, v in param_dict.items()})

def average_state_dicts(state_dicts: List[dict], weights: List[float]):
    """
    Weighted average of state dicts. weights should sum to 1 (or will be normalized).
    """
    if len(state_dicts) == 0:
        raise ValueError("No state dicts provided for averaging.")
    # normalize weights
    w = np.array(weights, dtype=float)
    if w.sum() <= 0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / w.sum()
    avg = {}
    for k in state_dicts[0].keys():
        avg_k = None
        for sd, ww in zip(state_dicts, w):
            v = sd[k].float() * float(ww)
            if avg_k is None:
                avg_k = v.clone()
            else:
                avg_k += v
        avg[k] = avg_k
    return avg

def federated_train_mlp(global_model, client_loaders, client_sample_counts, rounds=5, clients_per_round=None,
                       local_epochs=2, lr=1e-3, device='cpu', verbose=True):
    """
    Simple synchronous FedAvg:
    - global_model: initialized model
    - client_loaders: list of DataLoader objects (one per client)
    - client_sample_counts: list of ints (number of training samples per client)
    """
    num_clients = len(client_loaders)
    if clients_per_round is None or clients_per_round > num_clients:
        clients_per_round = num_clients

    global_state = get_model_params(global_model)
    history = []

    for r in range(1, rounds + 1):
        if verbose:
            print(f"\n--- Federated Round {r}/{rounds} ---")
        # sample clients (simple random without replacement)
        selected = random.sample(range(num_clients), clients_per_round)

        local_state_dicts = []
        local_weights = []
        local_metrics = []

        for cid in selected:
            # create a fresh model and load global weights
            local_model = copy.deepcopy(global_model)
            set_model_params(local_model, global_state, device=device)

            # local training
            train_loader = client_loaders[cid]
            local_model, n_samples = train_local_mlp(local_model, train_loader,
                                                    local_epochs=local_epochs, lr=lr, device=device, verbose=False)
            local_state = get_model_params(local_model)
            local_state_dicts.append(local_state)
            local_weights.append(float(n_samples))
            # evaluate locally (optional)
            local_eval = evaluate_model_on_loader(local_model, train_loader, device=device)
            local_metrics.append({'client_id': cid, 'train_samples': n_samples, **local_eval})

            if verbose:
                print(f"  Client {cid} trained on {n_samples} samples | local ROC={local_eval['roc']:.4f} AP={local_eval['ap']:.4f}")

        # aggregate
        avg_state = average_state_dicts(local_state_dicts, local_weights)
        # update global weights
        set_model_params(global_model, avg_state, device=device)
        global_state = get_model_params(global_model)

        # optional global evaluation placeholder (user can pass global validation loader)
        history.append({'round': r, 'selected_clients': selected, 'client_metrics': local_metrics})

    return global_model, history

# ----------------------------
# Example main using graphs as clients (modified)
# ----------------------------
def main(args):
    dataset_path = args.dataset_path
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Example dataset loading replaced by your Dataset objects earlier
    # Here we assume graphs is a list of objects, each containing precomputed X_train/X_test/y_train/y_test
    # In your original script you created `graphs = [Dataset(name) for name in graph_name]`
    # For federated MLP we treat each graph as a client.
    set_seed(42)

    # --- mocked loading of graphs for demonstration ---
    # If you already have Dataset objects as `graphs` in your environment, keep that.
    graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
    graphs = [Dataset(name, dataset_path) for name in graph_name]  # you used this earlier; keep it

    print("Number of clients (graphs):", len(graphs))
    for i in range(len(graphs)):
        print(f"Number of Anomalies in Graph {i}: {graphs[i].label.sum()}")
        print(f"Number of Anomalies in training set of Graph {i}: {graphs[i].label[graphs[i].train_idx].sum()}")

    # Convert provided graph data into per-client train loaders
    client_loaders = []
    client_train_counts = []
    client_val_loaders = []  # optional: per-client validation/test

    for graph in graphs:
        X_train, X_test, y_train, y_test = input_data_conversion(graph.x, graph.edge_idx, graph.edge_attrs, graph.train_idx,
                                                                 graph.test_idx, graph.label)
        # ensure numpy
        X_train = X_train.cpu().numpy()
        X_test = X_test.cpu().numpy()
        y_train = y_train.cpu().numpy()
        y_test = y_test.cpu().numpy()

        train_ds = TabularDataset(X_train, y_train)
        val_ds = TabularDataset(X_test, y_test)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        client_loaders.append(train_loader)
        client_val_loaders.append(val_loader)
        client_train_counts.append(len(train_ds))

    # device = 'cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    input_dim = client_loaders[0].dataset.X.shape[1]

    # if args.federated:
    # Initialize global model
    global_model = MLP3(input_dim=input_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
    # Federated training
    global_model, history = federated_train_mlp(
        global_model,
        client_loaders,
        client_train_counts,
        rounds=args.rounds,
        clients_per_round=args.clients_per_round,
        local_epochs=args.local_epochs,
        lr=args.lr,
        device=device,
        verbose=True
    )

    # Evaluate global model on each client's test/val loader
    results = []
    global_model.to(device)
    for i, val_loader in enumerate(client_val_loaders):
        eval_res = evaluate_model_on_loader(global_model, val_loader, device=device)
        print(f"[Global model] Eval on client {i} | ROC={eval_res['roc']:.4f} AP={eval_res['ap']:.4f} Type1={eval_res['type1']:.4f} Type2={eval_res['type2']:.4f}")
        results.append({"GraphName": graphs[i].name, "AUC": eval_res['roc'], "AP": eval_res['ap'],
                        "Type1": eval_res['type1'], "Type2": eval_res['type2']})

    pd.DataFrame(results).to_csv(output_dir / "MLP_federated_global_eval.csv", index=False)
    # Save history for inspection
    import json
    with (output_dir / "fed_history.json").open("w") as fh:
        json.dump(history, fh, default=str)

    # else:
    #     # Centralized (per-graph) training as in your original script
    #     results = {}
    #     for graph in graphs:
    #         X_train, X_test, y_train, y_test = input_data_conversion(graph.x, graph.edge_idx, graph.edge_attrs, graph.train_idx,
    #                                                                  graph.test_idx, graph.label)
    #         X_train = X_train.cpu().numpy()
    #         X_test = X_test.cpu().numpy()
    #         y_train = y_train.cpu().numpy()
    #         y_test = y_test.cpu().numpy()
    #
    #         print("Training model on graph:", graph.name)
    #         print("\nTraining 3-layer MLP on tabular transaction features on device:", device)
    #         train_ds = TabularDataset(X_train, y_train)
    #         test_ds = TabularDataset(X_test, y_test)
    #         train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    #         test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    #
    #         mlp = MLP3(input_dim=X_train.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout)
    #         mlp = train_local_mlp(mlp, train_loader, local_epochs=args.epochs, lr=args.lr, device=device, verbose=True)[0]
    #
    #         # Evaluate MLP on test set
    #         eval_res = evaluate_model_on_loader(mlp, test_loader, device=device)
    #         print(f"Final Results: roc={eval_res['roc']:.4f} | AUCPR={eval_res['ap']:.4f} | Type1={eval_res['type1']:.4f} | Type2={eval_res['type2']:.4f}")
    #         if 'MLP' not in results:
    #             results['MLP'] = [{
    #                 "GraphName": graph.name,
    #                 "AUC": eval_res['roc'],
    #                 "AP": eval_res['ap'],
    #                 "Type1": eval_res['type1'],
    #                 "Type2": eval_res['type2']}]
    #         else:
    #             results['MLP'].append({
    #                 "GraphName": graph.name,
    #                 "AUC": eval_res['roc'],
    #                 "AP": eval_res['ap'],
    #                 "Type1": eval_res['type1'],
    #                 "Type2": eval_res['type2']})
    #     for key, item in results.items():
    #         pd.DataFrame(results[key]).to_csv(f"../results/baseline/{key}_evaluation_results_federated.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--transactions_csv', type=str, default='transactions.csv')
    parser.add_argument('--nodes_csv', type=str, default=None)
    parser.add_argument('--use_smote', action='store_true')
    parser.add_argument('--use_cuda', action='store_true')
    parser.add_argument('--epochs', type=int, default=500)               # used for centralized (local training)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--gnn_hidden', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.2)
    # Federated options
    parser.add_argument('--federated', action='store_true', help='Run federated training (FedAvg) for MLP')
    parser.add_argument('--rounds', type=int, default=500, help='Federated rounds')
    parser.add_argument('--local_epochs', type=int, default=3, help='Local epochs per client per round')
    parser.add_argument('--clients_per_round', type=int, default=None, help='Number of clients sampled each round (default: all)')
    parser.add_argument('--dataset_path', type=str, default='../dataset/large_dataset_no_distribution_shift/')
    parser.add_argument('--output-dir', type=str, default='./results/generated_federated_mlp')
    # parser.add_argument('--dataset_path', type=str, default='../dataset/large_dataset_nonchronological/')
    args = parser.parse_args()
    main(args)
