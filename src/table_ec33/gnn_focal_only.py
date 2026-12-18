"""Federated GNN plus focal loss for Table EC.33 on the saved full-data graphs."""

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch import nn
from torch.nn import functional as F

# Use the same full-data loader, graph features and saved split as the main run.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_scale.utils import Dataset  # noqa: E402

MARKETS = ('US bank', 'Germany Bank', 'France Bank', 'Italy Bank',
           'Spain Bank', 'China Bank', 'Rest_countries')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


class GraphEncoder(nn.Module):
    """Three-stage propagated-feature encoder from full_scale/model.py."""

    def __init__(self, in_dim, hidden_dim=512, embed_dim=512):
        super().__init__()
        self.convs = nn.ModuleList(nn.Linear(in_dim, hidden_dim) for _ in range(3))
        self.output = nn.Linear(hidden_dim * 3, embed_dim)

    def forward(self, x_list):
        return self.output(torch.cat(
            [layer(F.relu(x_list[i])) for i, layer in enumerate(self.convs)], dim=1))


class EdgeClassifier(nn.Module):
    """Edge decoder from full_scale/model.py."""

    def __init__(self, embed_dim, edge_feat_dim, hidden_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * embed_dim + edge_feat_dim, hidden_dim),
                                 nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, h, edge_pairs, edge_attrs):
        src, dst = edge_pairs
        z = torch.cat((h[src], h[dst] - h[src], edge_attrs), dim=1)
        return torch.sigmoid(self.mlp(z)).view(-1)


class GNNFocalOnly(nn.Module):
    def __init__(self, in_dim, edge_feat_dim, hidden_dim=512, embed_dim=512):
        super().__init__()
        self.encoder = GraphEncoder(in_dim, hidden_dim, embed_dim)
        self.decoder = EdgeClassifier(embed_dim, edge_feat_dim, hidden_dim)

    def forward(self, graph):
        return self.decoder(self.encoder(graph.x_list), graph.edge_idx.T, graph.edge_attrs)


def focal_loss(probabilities, targets, alpha=0.9, gamma=4.0):
    """Full-data detector's focal loss, without any auxiliary loss."""
    p = probabilities.clamp(1e-6, 1 - 1e-6)
    y = targets.float()
    return (-alpha * (1 - p).pow(gamma) * y * p.log()
            - (1 - alpha) * p.pow(gamma) * (1 - y) * torch.log(1 - p)).mean()


def metrics(labels, scores):
    labels = np.asarray(labels).reshape(-1).astype(int)
    scores = np.asarray(scores).reshape(-1)
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.5, labels=[0, 1]).ravel()
    return dict(AUC=float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float('nan'),
                AP=float(average_precision_score(labels, scores)) if np.any(labels) else float('nan'),
                Type1=float(fp / (fp + tn)) if fp + tn else float('nan'),
                Type2=float(fn / (fn + tp)) if fn + tp else float('nan'),
                N_test=len(labels), N_positive=int(labels.sum()))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def train(graphs, args, device):
    in_dim, edge_dim = graphs[0].x_list[0].shape[1], graphs[0].edge_attrs.shape[1]
    for graph in graphs:
        if graph.x_list[0].shape[1] != in_dim or graph.edge_attrs.shape[1] != edge_dim:
            raise ValueError(f'Feature dimensions differ for {graph.name}')
    global_model = GNNFocalOnly(in_dim, edge_dim, args.hidden_dim, args.embed_dim).to(device)
    sizes = [int(graph.train_idx.numel()) for graph in graphs]
    if any(size == 0 for size in sizes):
        raise ValueError('Every market needs training edges')
    weights = [size / sum(sizes) for size in sizes]

    for round_number in range(1, args.fed_rounds + 1):
        states, losses = [], []
        for graph in graphs:
            local_model = copy.deepcopy(global_model)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=args.lr,
                                         weight_decay=args.weight_decay)
            local_model.train()
            for _ in range(args.local_epochs):
                optimizer.zero_grad(set_to_none=True)
                prediction = local_model(graph)
                selected = graph.train_idx
                loss = focal_loss(prediction[selected], graph.label[selected],
                                  args.focal_alpha, args.focal_gamma)
                loss.backward()
                optimizer.step()
            states.append({k: v.detach().clone() for k, v in local_model.state_dict().items()})
            losses.append(float(loss.detach().cpu()))
            del local_model
        with torch.no_grad():
            global_model.load_state_dict({
                key: sum(state[key] * weight for state, weight in zip(states, weights))
                for key in global_model.state_dict()})
        if round_number == 1 or round_number % args.log_every == 0 or round_number == args.fed_rounds:
            print(f'Round {round_number}/{args.fed_rounds}: mean focal loss '
                  f'{np.mean(losses):.6f}', flush=True)
    return global_model


def main(args):
    if min(args.fed_rounds, args.local_epochs, args.log_every) < 1:
        raise ValueError('Rounds, local epochs and log interval must be positive')
    set_seed(args.seed)
    dataset, output = Path(args.dataset), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    graphs = [Dataset(name, prefix=str(dataset) + '/') for name in MARKETS]
    model = train(graphs, args, device)
    rows, all_labels, all_scores = [], [], []
    model.eval()
    with torch.no_grad():
        for graph in graphs:
            selected = graph.test_idx
            labels = graph.label[selected].cpu().numpy()
            scores = model(graph)[selected].cpu().numpy()
            rows.append(dict(GraphName=graph.name, **metrics(labels, scores)))
            all_labels.append(labels)
            all_scores.append(scores)
    market_rows = pd.DataFrame(rows)
    macro = {key: float(market_rows[key].mean()) for key in ('AUC', 'AP', 'Type1', 'Type2')}
    macro.update(N_test=int(market_rows.N_test.sum()), N_positive=int(market_rows.N_positive.sum()))
    rows.append(dict(GraphName='Overall (macro)', **macro))
    rows.append(dict(GraphName='Overall (pooled)',
                     **metrics(np.concatenate(all_labels), np.concatenate(all_scores))))
    metrics_path = output / 'gnn_focal_only_metrics.csv'
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    checkpoint = output / 'gnn_focal_only_weights.pth'
    torch.save(model.state_dict(), checkpoint)
    manifest = dict(model='graph encoder + edge classifier + focal loss',
                    dataset=str(dataset.resolve()),
                    graph_sha256={name: sha256(dataset / f'{name}_graph.npz') for name in MARKETS},
                    checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint),
                    seed=args.seed, fed_rounds=args.fed_rounds, local_epochs=args.local_epochs,
                    lr=args.lr, weight_decay=args.weight_decay,
                    focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,
                    threshold=0.5, aggregation='training-edge-count weighted FedAvg',
                    split='saved per-market train_idx and test_idx')
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Saved {metrics_path} and {checkpoint}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='./data/full_graphs')
    parser.add_argument('--output-dir', default='./results/generated_ec33_gnn_focal')
    parser.add_argument('--fed-rounds', type=int, default=2000)
    parser.add_argument('--local-epochs', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--focal-alpha', type=float, default=0.9)
    parser.add_argument('--focal-gamma', type=float, default=4.0)
    parser.add_argument('--hidden-dim', type=int, default=512)
    parser.add_argument('--embed-dim', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=10)
    main(parser.parse_args())
