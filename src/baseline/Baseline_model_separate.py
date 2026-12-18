"""
train_detection.py

Edge-level money-laundering detection:
- Classical ML: LogisticRegression, SVC, RandomForest
- Deep MLP: 3-layer MLP on transaction features
- Deep GNN: 3-layer GCN to produce node embeddings; edge classification by
           concatenating src/dst embeddings with edge features and a 3-layer MLP.

Adjust file paths and column names for your dataset.

Assumptions:
- transactions.csv contains one row per transaction with columns:
    src_account, dst_account, amount, <other features...>, is_laundering
- nodes.csv (optional) contains per-account features (account_id, feat1, feat2, ...)
  If nodes.csv not provided the script will aggregate per-account features from transactions.
"""

import pandas as pd
import hashlib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, classification_report,  confusion_matrix


import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from federated_mlp_utils import *


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

# Optional: imbalanced-learn
# try:
#     from imblearn.over_sampling import SMOTE
#     has_smote = True
# except Exception:
#     has_smote = False

# Optional: PyTorch Geometric for GNN
try:
    import torch_geometric
    from torch_geometric.data import Data as GeoData
    from torch_geometric.nn import GCNConv, global_mean_pool
    from torch_geometric.loader import DataLoader as GeoDataLoader
    has_pyg = True
except Exception:
    has_pyg = False
    # We'll still provide non-PyG fallback message later.

import argparse
import random
from typing import List

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------
# Helper functions
# ----------------------------
def load_data(transactions_csv='transactions.csv', nodes_csv=None):
    """
    Load transactions and optionally node features.
    Expects transactions to have: src_account, dst_account, is_laundering (0/1), and features.
    """
    tx = pd.read_csv(transactions_csv)
    if 'is_laundering' not in tx.columns:
        raise ValueError("transactions CSV must contain 'is_laundering' column (0/1).")

    # If nodes provided, load them; otherwise derive simple node features (degree, total amount in/out)
    if nodes_csv and os.path.exists(nodes_csv):
        nodes = pd.read_csv(nodes_csv)
    else:
        # derive per-account aggregated features from transactions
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

        nodes = pd.merge(src_agg, dst_agg, left_on='src_account', right_on='account', how='outer')
        # Fix columns: some merge artifacts
        if 'src_account' in nodes.columns:
            nodes = nodes.rename(columns={'src_account': 'account'}).drop(columns=['account'], errors='ignore')
        # Fill NaNs with 0
        nodes = nodes.fillna(0)
        # Ensure account id column named 'account' or 'account_id'
        if 'account' not in nodes.columns:
            # create account list
            accounts = pd.Index(pd.concat([tx['src_account'], tx['dst_account']]).unique())
            nodes = pd.DataFrame({'account': accounts})
    return tx, nodes

# ----------------------------
# Preprocessing for tabular models
# ----------------------------
def prepare_tabular_features(tx: pd.DataFrame, feature_columns: List[str], scaler=None):
    """
    Return X (features) and y (labels) for transaction-level classification.
    feature_columns: columns present in tx to use as features (numerical or categorical).
    scaler: optional fitted StandardScaler, if None will fit a new one
    """
    X = tx[feature_columns].copy()
    y = tx['is_laundering'].astype(int).values

    # Identify numeric vs categorical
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
# Simple PyTorch Dataset for MLP
# ----------------------------
class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ----------------------------
# 3-layer MLP (binary)
# ----------------------------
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

    def FocalLoss(self, p, targets, alpha=0.9, gamma=2.0, reduction='mean'):
        # sigmoid for probabilities
        # p = torch.sigmoid(logits)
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
# GNN components: 3-layer GCN + edge classifier
# ----------------------------
if has_pyg:
    class GCNEncoder(nn.Module):
        def __init__(self, in_dim, hidden_dim=128, out_dim=128, dropout=0.2):
            super().__init__()
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.conv3 = GCNConv(hidden_dim, out_dim)
            self.dropout = dropout
        def forward(self, x, edge_index):
            x = F.relu(self.conv1(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.conv3(x, edge_index)  # raw embeddings
            return x

    class EdgeClassifier(nn.Module):
        def __init__(self, node_emb_dim, edge_feat_dim=0, hidden_dim=128):
            super().__init__()
            input_dim = 2*node_emb_dim + edge_feat_dim
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.fc3 = nn.Linear(hidden_dim, 1)
        def forward(self, h_src, h_dst, edge_feats=None):
            if edge_feats is None:
                x = torch.cat([h_src, h_dst], dim=1)
            else:
                x = torch.cat([h_src, h_dst, edge_feats], dim=1)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return torch.sigmoid(self.fc3(x))
else:
    # placeholders if PyG not installed
    pass

# ----------------------------
# Training & evaluation utilities
# ----------------------------
def evaluate_sklearn_model(model, X_test, y_test):
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    # y_pred = (y_proba >= 0.5).astype(int)
    # prec, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
    roc = roc_auc_score(y_test, y_proba)
    # roc = roc_auc_score(y_tr, y_p)
    ap = average_precision_score(y_test, y_proba)
    type1, type2 = compute_type_errors(y_test, y_proba, threshold=0.5)
    return {'roc': roc, 'ap': ap, 'type1': type1, 'type2': type2}



# RF alone is evaluated at two operating points. Other models retain their evaluator.
def rf_references_from_checkpoint(graphs, args):
    """Load our detector once and compute each country's test alert budget in memory."""
    import importlib.util

    weights = Path(args.detector_weights).resolve()
    checkpoint = hashlib.sha256(weights.read_bytes()).hexdigest()
    if args.detector_checkpoint != 'auto' and checkpoint != args.detector_checkpoint:
        raise ValueError('Detector weights differ from --detector-checkpoint')
    model_path = Path(__file__).resolve().parents[1] / 'model.py'
    spec = importlib.util.spec_from_file_location('_rf_reference_detector', model_path)
    model_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_module)
    device = graphs[0].edge_attrs.device
    detector = model_module.WholeModel(
        in_dim=graphs[0].x.shape[1], edge_feat_dim=graphs[0].edge_attrs.shape[1]).to(device)
    detector.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    detector.eval()
    print(f'Loaded detector: {weights}\nDetector checkpoint SHA256: {checkpoint}')
    references = {}
    with torch.inference_mode():
        for graph in graphs:
            _, predictions = detector(graph, graph.edge_attrs)
            scores = predictions.detach().cpu().numpy().reshape(-1)
            test = graph.test_idx.detach().cpu().numpy()
            if len(scores) != graph.label.numel() or not np.isfinite(scores).all():
                raise ValueError(f'{graph.name}: invalid detector prediction shape/values')
            if np.any((scores < 0) | (scores > 1)):
                raise ValueError('Detector must return probabilities in [0, 1]')
            if len(np.unique(test)) != len(test):
                raise ValueError('Test edge IDs must be unique')
            # Raw detector predictions only: do not substitute training labels or PPR scores.
            test_scores = scores[test]
            labels = graph.label.detach().cpu().numpy()[test]
            k = int(np.count_nonzero(test_scores >= 0.5))
            ap = average_precision_score(labels, test_scores) if np.any(labels == 1) else np.nan
            graph_path = Path(args.dataset_path) / (graph.name + '_graph.npz')
            references[graph.name] = dict(
                k=k, edge_ids=test, detector_scores=test_scores.copy(), checkpoint=checkpoint, weights=str(weights), detector_ap=ap,
                graph_sha256=hashlib.sha256(graph_path.read_bytes()).hexdigest())
            print(f'Detector {graph.name}: test alerts k={k}, test AP={ap:.6f}')
    return references


def rf_top_k(scores, edge_ids, k):
    """Exactly k highest RF scores; ties use ascending original graph-edge index."""
    scores, edge_ids = np.asarray(scores), np.asarray(edge_ids)
    if scores.ndim != 1 or edge_ids.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('Require aligned, finite one-dimensional scores and edge IDs')
    if len(np.unique(edge_ids)) != len(edge_ids) or not 0 <= k <= len(scores):
        raise ValueError('Require unique edge IDs and 0 <= k <= test size')
    selected = np.zeros(len(scores), dtype=bool)
    selected[np.lexsort((edge_ids, -scores))[:k]] = True
    return selected


def rf_paired_type2_bootstrap(y_test, rf_scores, detector_scores, edge_ids,
                              draws=2000, seed=42):
    """Positive-edge paired bootstrap for two fixed RF operating points.

    Type II is conditional on the true-positive class, so resample the same
    positive test rows for both methods. Alert counts and rankings stay fixed.
    A positive RF-minus-detector difference favors the detector.
    """
    y = np.asarray(y_test).reshape(-1)
    rf = np.asarray(rf_scores).reshape(-1)
    detector = np.asarray(detector_scores).reshape(-1)
    ids = np.asarray(edge_ids).reshape(-1)
    if not (len(y) == len(rf) == len(detector) == len(ids)):
        raise ValueError('RF, detector, labels and edge IDs must align')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(detector).all():
        raise ValueError('Require binary labels and finite detector scores')
    positives = np.flatnonzero(y == 1)
    if len(positives) == 0:
        raise ValueError('Paired Type II bootstrap needs positive test edges')
    k_detector = int(np.count_nonzero(detector >= .5))
    rf_threshold = rf >= .5
    rf_matched = rf_top_k(rf, ids, k_detector)
    detector_threshold = detector >= .5
    detector_at_rf_count = rf_top_k(detector, ids, int(rf_threshold.sum()))
    rng = np.random.default_rng(seed)
    # Only positive-row multiplicities affect Type II. Same indices pair methods.
    samples = rng.integers(len(positives), size=(draws, len(positives)))
    def estimate(mask):
        missed = (~mask[positives]).astype(float)
        values = missed[samples].mean(axis=1)
        return float(missed.mean()), values
    rf_t, rf_t_draw = estimate(rf_threshold)
    rf_k, rf_k_draw = estimate(rf_matched)
    own_t, own_t_draw = estimate(detector_threshold)
    own_rf, own_rf_draw = estimate(detector_at_rf_count)
    def interval(values):
        return tuple(float(v) for v in np.quantile(values, [.025, .975]))
    return {
        'threshold_0.5': (own_rf, interval(own_rf_draw),
                          rf_t-own_rf, interval(rf_t_draw-own_rf_draw)),
        'matched_top_k': (own_t, interval(own_t_draw),
                          rf_k-own_t, interval(rf_k_draw-own_t_draw)),
    }


def evaluate_rf_both(model, X_test, y_test, market, reference):
    """Fit once outside this function; AUC/AP always use the same raw RF scores."""
    probabilities = model.predict_proba(X_test)
    positive = np.flatnonzero(model.classes_ == 1)
    scores = probabilities[:, positive[0]] if len(positive) else np.zeros(len(y_test))
    y_test = np.asarray(y_test).reshape(-1)
    k = reference['k']
    top_k = rf_top_k(scores, reference['edge_ids'], k)
    if not np.isin(y_test, [0, 1]).all() or len(y_test) != len(scores):
        raise ValueError('RF evaluation requires aligned binary labels')
    auc = roc_auc_score(y_test, scores) if len(np.unique(y_test)) == 2 else np.nan
    ap = average_precision_score(y_test, scores) if np.any(y_test == 1) else np.nan
    intervals = rf_paired_type2_bootstrap(
        y_test, scores, reference['detector_scores'], reference['edge_ids'])
    rows = []
    for rule, selected in [('threshold_0.5', scores >= 0.5), ('matched_top_k', top_k)]:
        tn, fp, fn, tp = confusion_matrix(y_test, selected, labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, selected, average='binary', zero_division=0)
        row = dict(GraphName=market, DecisionRule=rule, AUC=auc, AP=ap,
                   Type1=fp / (fp + tn) if fp + tn else np.nan,
                   Type2=fn / (fn + tp) if fn + tp else np.nan,
                   Precision=precision, Recall=recall, F1=f1, ReferenceK=k,
                   PredictedPositives=int(selected.sum()), NTest=len(y_test),
                   TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                   DetectorCheckpoint=reference['checkpoint'],
                   DetectorWeights=reference['weights'], DetectorAP=reference['detector_ap'],
                   SourceGraphSHA256=reference['graph_sha256'])
        rows.append(row)
        print(f"RF {market} {rule}: k={k}, alerts={row['PredictedPositives']}, "
              f"AUC={auc:.4f}, AP={ap:.4f}, Type1={row['Type1']:.4f}, "
              f"Type2={row['Type2']:.4f}, precision={precision:.4f}, recall={recall:.4f}, F1={f1:.4f}")
    return rows


def compute_type_errors(y_true, y_score, threshold=0.5, EPS=1e-8):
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

def train_pytorch_binary(model, train_loader, n_epochs=20, lr=1e-3, device='cpu', class_weight=None):
    model.to(device)
    # BCEWithLogits if outputs without sigmoid. Our models produce sigmoid so use BCELoss
    # criterion = nn.BCELoss(weight=class_weight) if class_weight is not None else nn.BCELoss()
    criterion = model.FocalLoss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, n_epochs+1):
        model.train()
        total_loss = 0.0
        y_p, y_tr = [], []
        for Xb, yb in train_loader:
            y_tr.append(yb.numpy())
            Xb = Xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            y_pred = model(Xb)
            y_p.append(y_pred.detach().cpu().numpy())
            loss = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * Xb.size(0)
        y_p = np.vstack(y_p)
        y_tr = np.vstack(y_tr)
        roc = roc_auc_score(y_tr, y_p)
        ap = average_precision_score(y_tr, y_p)
        type1, type2 = compute_type_errors(y_tr, y_p, threshold=0.5)
        # print progress
        print(f"Epoch {epoch}/{n_epochs} | train_loss={total_loss/len(train_loader.dataset):.4f} | roc={roc:.4f} | AUCPR={ap:.4f} | Type1={type1:.4f} | Type2={type2:.4f}")
    return model

# ----------------------------
# Build PyG graph and edge dataset
# ----------------------------
def build_pyg_data(tx: pd.DataFrame, nodes: pd.DataFrame, node_feat_cols: List[str], edge_feat_cols: List[str]):
    """
    Returns a torch_geometric.data.Data object with:
    - x: node features matrix (num_nodes x node_feat_dim)
    - edge_index: [2, num_edges] long tensor (directed)
    - edge_attr: edge features (num_edges x edge_feat_dim)
    - edge_label: edge labels (num_edges,)
    - mapping: account_id -> node_idx
    """
    # unique accounts
    accounts = pd.Index(pd.concat([tx['src_account'], tx['dst_account']]).unique())
    mapping = {acc: i for i, acc in enumerate(accounts)}
    num_nodes = len(accounts)

    # node features
    if node_feat_cols is not None and len(node_feat_cols) > 0 and nodes is not None:
        # ensure nodes table keyed by 'account'
        if 'account' not in nodes.columns:
            if 'account_id' in nodes.columns:
                nodes = nodes.rename(columns={'account_id':'account'})
            else:
                raise ValueError("nodes dataframe must contain 'account' column if node features are provided.")
        nodes = nodes.set_index('account').reindex(accounts).fillna(0)
        x = torch.tensor(nodes[node_feat_cols].values, dtype=torch.float)
    else:
        # fallback: one-hot account id (not recommended for large graphs). Use degree + amount features instead
        deg_src = tx.groupby('src_account').size().reindex(accounts).fillna(0).values
        deg_dst = tx.groupby('dst_account').size().reindex(accounts).fillna(0).values
        total_in = tx.groupby('dst_account')['amount'].sum().reindex(accounts).fillna(0).values
        total_out = tx.groupby('src_account')['amount'].sum().reindex(accounts).fillna(0).values
        x = torch.tensor(np.vstack([deg_src, deg_dst, total_in, total_out]).T.astype(float), dtype=torch.float)

    # edges
    src_idx = tx['src_account'].map(mapping).values
    dst_idx = tx['dst_account'].map(mapping).values
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)

    if edge_feat_cols and len(edge_feat_cols) > 0:
        edge_attr = torch.tensor(tx[edge_feat_cols].fillna(0).values, dtype=torch.float)
    else:
        edge_attr = None

    edge_label = torch.tensor(tx['is_laundering'].astype(int).values, dtype=torch.long)

    pyg = GeoData(x=x, edge_index=edge_index, edge_attr=edge_attr, y=edge_label)
    return pyg, mapping

# Edge dataset class for PyG-style training (non-mini-batch simple training)
if has_pyg:
    class EdgeDataset(torch.utils.data.Dataset):
        def __init__(self, edge_index, edge_attr, labels):
            # edge_index: [2, E], edge_attr: [E, F] or None
            self.edge_index = edge_index
            self.edge_attr = edge_attr
            self.labels = labels
            self.E = edge_index.size(1)
        def __len__(self):
            return self.E
        def __getitem__(self, idx):
            src = self.edge_index[0, idx]
            dst = self.edge_index[1, idx]
            edge_feat = None if self.edge_attr is None else self.edge_attr[idx]
            label = self.labels[idx].float().unsqueeze(0)
            return src, dst, edge_feat, label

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
# Main flow
# ----------------------------
def main(args):
    dataset_path = str(Path(args.dataset_path).resolve()) + os.sep
    # -------------------
    # Load
    # -------------------
    graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
    # graph_name = ['Spain Bank', 'China Bank', 'Rest_countries']
    # graph_name = ['China Bank', 'Rest_countries']
    set_seed(42)
    # print("Converting to PyG Data...")
    # clients = []
    graphs = [Dataset(name, dataset_path) for name in graph_name]
    for i in range(len(graphs)):
        print(f"Number of Anomalies in Graph {i}: {graphs[i].label.sum()}")
        print(f"Number of Anomalies in training set of Graph {i}: {graphs[i].label[graphs[i].train_idx].sum()}")

    # -------------------
    # Train classical sklearn models
    # -------------------
    models = {
        'logreg': LogisticRegression(class_weight='balanced', max_iter=2000),
        'svm': SVC(probability=True, kernel='poly', C=0.01),
        'rf': RandomForestClassifier(n_estimators=500,max_depth=30, n_jobs=-1, random_state=SEED)
        }
    rf_references = rf_references_from_checkpoint(graphs, args) if 'rf' in models else {}
    results = {}
    for graph in graphs:
        # graph = graphs[6]
        X_train, X_test, y_train, y_test = input_data_conversion(graph.x, graph.edge_idx, graph.edge_attrs, graph.train_idx,
                                                                 graph.test_idx, graph.label)
        X_train = X_train.cpu().numpy()
        X_test = X_test.cpu().numpy()
        y_train = y_train.cpu().numpy()
        y_test = y_test.cpu().numpy()

        for name, model in models.items():
            if name == 'rf':
                print(f"Training RF once on {graph.name}")
                model.fit(X_train, y_train)
                results.setdefault('rf', []).extend(evaluate_rf_both(
                    model, X_test, y_test, graph.name, rf_references[graph.name]))
                continue
            # for graph in graphs:
            print(f"Training {name} on graph: ", graph.name)
            model.fit(X_train, y_train)
            print(f"\nTraining {name} ...")
            model.fit(X_train, y_train)
            metrics = evaluate_sklearn_model(model, X_test, y_test)
            print(f"{name} test results on {graph.name} Dataset: roc={metrics['roc']:.4f} | AUCPR={metrics['ap']:.4f} | Type1={metrics['type1']:.4f} | Type2={metrics['type2']:.4f}")
            if name not in results:
                results[name] = [{
                    "GraphName": graph.name,
                    "AUC": metrics['roc'],
                    "AP": metrics['ap'],
                    "Type1": metrics['type1'],
                    "Type2": metrics['type2']}]
            else:
                results[name].append({
                    "GraphName": graph.name,
                    "AUC": metrics['roc'],
                    "AP": metrics['ap'],
                    "Type1": metrics['type1'],
                    "Type2": metrics['type2']})
        # # -------------------
        # # Train 3-layer MLP (PyTorch)
        # # -------------------
        print("Training model on graph:", graph.name)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print("\nTraining 3-layer MLP on tabular transaction features on device:", device)
        train_ds = TabularDataset(X_train, y_train)
        test_ds = TabularDataset(X_test, y_test)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)

        mlp = MLP3(input_dim=X_train.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout)
        mlp = train_pytorch_binary(mlp, train_loader, n_epochs=args.epochs, lr=args.lr, device=device, class_weight=None)

        # Evaluate MLP on test set
        mlp.eval()
        ys, yps = [], []
        with torch.no_grad():
            for Xb, yb in test_loader:
                Xb = Xb.to(device)
                yp = mlp(Xb).cpu().numpy()
                ys.append(yb.numpy())
                yps.append(yp)
        y_tr = np.vstack(ys)
        y_p = np.vstack(yps)
        roc = roc_auc_score(y_tr, y_p)
        ap = average_precision_score(y_tr, y_p)
        type1, type2 = compute_type_errors(y_tr, y_p, threshold=0.5)
        print(f"Final Results: roc={roc:.4f} | AUCPR={ap:.4f} | Type1={type1:.4f} | Type2={type2:.4f}")
        if 'MLP' not in results:
            results['MLP'] = [{
                "GraphName": graph.name,
                "AUC": roc,
                "AP": ap,
                "Type1": type1,
                "Type2": type2}]
        else:
            results['MLP'].append({
                "GraphName": graph.name,
                "AUC": roc,
                "AP": ap,
                "Type1": type1,
                "Type2": type2})
    for key, item in results.items():
        if key == 'rf':
            output = Path(args.rf_output)
            output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(item).to_csv(output, index=False)
            print(f"Saved both RF decision rules to {output.resolve()}")
            continue
        pd.DataFrame(results[key]).to_csv(Path(args.rf_output).parent / f"{key}_evaluation_results_separate.csv", index=False)
    # pd.DataFrame(results).to_csv("evaluation_results.csv", index=False)
    # -------------------
    # Build and train GNN (if PyG available)
    # -------------------
    # print("\nBuilding PyG data and training 3-layer GCN + edge classifier...")
    # # Node feature columns (from nodes dataframe) — choose numeric columns automatically excluding account id
    # node_cols = [c for c in nodes.columns if c != 'account' and np.issubdtype(nodes[c].dtype, np.number)]
    # # Edge feature columns - choose from transactions (excluding id/label columns)
    # edge_cols = [c for c in tx.columns if c not in ['src_account', 'dst_account', 'is_laundering', 'timestamp'] and c in tx_feature_cols]
    #
    # pyg, mapping = build_pyg_data(tx, nodes, node_feat_cols=node_cols, edge_feat_cols=edge_cols)
    # # Train/val/test split for edges (by index)
    # E = pyg.edge_index.size(1)
    # edge_indices = np.arange(E)
    # y_edges = pyg.y.numpy()
    # e_train, e_temp = train_test_split(edge_indices, test_size=0.4, stratify=y_edges, random_state=SEED)
    # e_val, e_test = train_test_split(e_temp, test_size=0.5, stratify=y_edges[e_temp], random_state=SEED)
    #
    # # Create dataloaders
    # edge_train_ds = EdgeDataset(pyg.edge_index, pyg.edge_attr, pyg.y)
    # edge_val_ds = EdgeDataset(pyg.edge_index, pyg.edge_attr, pyg.y)
    # edge_test_ds = EdgeDataset(pyg.edge_index, pyg.edge_attr, pyg.y)
    #
    # def make_edge_loader(indices, batch_size=1024, shuffle=True):
    #     # Wrapper to sample only those edges
    #     subset = torch.utils.data.Subset(edge_train_ds, indices)
    #     return DataLoader(subset, batch_size=batch_size, shuffle=shuffle)
    #
    # train_loader = DataLoader(torch.utils.data.Subset(edge_train_ds, e_train), batch_size=args.batch_size, shuffle=True)
    # val_loader = DataLoader(torch.utils.data.Subset(edge_val_ds, e_val), batch_size=args.batch_size)
    # test_loader = DataLoader(torch.utils.data.Subset(edge_test_ds, e_test), batch_size=args.batch_size)
    #
    # # Prepare model
    # node_in_dim = pyg.x.size(1)
    # node_emb_dim = args.gnn_hidden
    # encoder = GCNEncoder(in_dim=node_in_dim, hidden_dim=args.gnn_hidden, out_dim=node_emb_dim, dropout=args.dropout)
    # edge_feat_dim = 0 if pyg.edge_attr is None else pyg.edge_attr.size(1)
    # edge_clf = EdgeClassifier(node_emb_dim=node_emb_dim, edge_feat_dim=edge_feat_dim, hidden_dim=args.hidden_dim)
    # encoder.to(device)
    # edge_clf.to(device)
    #
    # # combine parameters
    # all_params = list(encoder.parameters()) + list(edge_clf.parameters())
    # optimizer = torch.optim.Adam(all_params, lr=args.lr)
    # criterion = nn.BCELoss()
    #
    # # Precompute adjacency (edge_index) and optionally move to device
    # edge_index = pyg.edge_index.to(device)
    # x_nodes = pyg.x.to(device)
    # edge_attr = None if pyg.edge_attr is None else pyg.edge_attr.to(device)
    #
    # best_val_f1 = 0.0
    # for epoch in range(1, args.epochs + 1):
    #     encoder.train(); edge_clf.train()
    #     total_loss = 0.0
    #     # Option: compute node embeddings once per epoch
    #     node_emb = encoder(x_nodes, edge_index)  # [N, D]
    #     # iterate batches of edges
    #     for batch in train_loader:
    #         src_idx, dst_idx, e_feat, label = batch
    #         src_idx = src_idx.to(device)
    #         dst_idx = dst_idx.to(device)
    #         label = label.to(device)
    #         if e_feat is not None:
    #             e_feat = e_feat.to(device)
    #         h_src = node_emb[src_idx]
    #         h_dst = node_emb[dst_idx]
    #         optimizer.zero_grad()
    #         y_hat = edge_clf(h_src, h_dst, e_feat)
    #         loss = criterion(y_hat, label)
    #         loss.backward()
    #         optimizer.step()
    #         total_loss += loss.item() * src_idx.size(0)
    #     # validation
    #     encoder.eval(); edge_clf.eval()
    #     ys, yps = [], []
    #     with torch.no_grad():
    #         node_emb = encoder(x_nodes, edge_index)
    #         for batch in val_loader:
    #             src_idx, dst_idx, e_feat, label = batch
    #             src_idx = src_idx.to(device); dst_idx = dst_idx.to(device)
    #             label = label.to(device)
    #             if e_feat is not None:
    #                 e_feat = e_feat.to(device)
    #             h_src = node_emb[src_idx]; h_dst = node_emb[dst_idx]
    #             yp = edge_clf(h_src, h_dst, e_feat)
    #             ys.append(label.cpu().numpy()); yps.append(yp.cpu().numpy())
    #     ys = np.vstack(ys); yps = np.vstack(yps)
    #     ypred = (yps >= 0.5).astype(int)
    #     prec, recall, f1, _ = precision_recall_fscore_support(ys, ypred, average='binary', zero_division=0)
    #     roc = roc_auc_score(ys, yps)
    #     print(f"GNN Epoch {epoch}/{args.epochs} | train_loss={total_loss/len(train_loader.dataset):.4f} | val_f1={f1:.4f} | val_auc={roc:.4f}")
    #     if f1 > best_val_f1:
    #         best_val_f1 = f1
    #         best_state = {
    #             'encoder': encoder.state_dict(),
    #             'edge_clf': edge_clf.state_dict()
    #         }
    #
    # # load best and evaluate on test
    # if best_state:
    #     encoder.load_state_dict(best_state['encoder'])
    #     edge_clf.load_state_dict(best_state['edge_clf'])
    #
    # encoder.eval(); edge_clf.eval()
    # ys, yps = [], []
    # with torch.no_grad():
    #     node_emb = encoder(x_nodes, edge_index)
    #     for batch in test_loader:
    #         src_idx, dst_idx, e_feat, label = batch
    #         src_idx = src_idx.to(device); dst_idx = dst_idx.to(device)
    #         if e_feat is not None:
    #             e_feat = e_feat.to(device)
    #         h_src = node_emb[src_idx]; h_dst = node_emb[dst_idx]
    #         yp = edge_clf(h_src, h_dst, e_feat)
    #         ys.append(label.cpu().numpy()); yps.append(yp.cpu().numpy())
    # ys = np.vstack(ys); yps = np.vstack(yps)
    # ypred = (yps >= 0.5).astype(int)
    # prec, recall, f1, _ = precision_recall_fscore_support(ys, ypred, average='binary', zero_division=0)
    # print(f"GNN test results: precision={prec:.4f}, recall={recall:.4f}, f1={f1:.4f}, roc_auc={roc_auc_score(ys, yps):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--transactions_csv', type=str, default='transactions.csv')
    parser.add_argument('--dataset_path', type=str, default='../dataset/large_dataset_no_distribution_shift_fixed_min_max/')
    parser.add_argument('--nodes_csv', type=str, default=None)
    parser.add_argument('--use_smote', action='store_true')
    parser.add_argument('--use_cuda', action='store_true')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--gnn_hidden', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--detector-weights', default=str(Path(__file__).resolve().parents[1] / 'model_weights.pth'),
                        help='Detector checkpoint loaded for fresh inference during this run')
    parser.add_argument('--detector-checkpoint', default='0c84c5812df2302f9061ca870ca01c6a8f69973b1be626c497f6345d4c7061ef',
                        help='Expected detector checkpoint SHA256')
    parser.add_argument('--rf-output', default=str(Path(__file__).resolve().parents[1] / 'results' / 'baseline' / 'rf_comparison_separate.csv'))
    args = parser.parse_args()
    main(args)
