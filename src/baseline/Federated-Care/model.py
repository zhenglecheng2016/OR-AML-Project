import torch.nn as nn
import torch
from torch_geometric.nn import SAGEConv
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED_DIM = 128
HIDDEN_DIM = 128
SEED = 42

# -------------------------
# Model
# -------------------------
class Encoder(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN_DIM, out=EMBED_DIM, num_layers=2, dropout=0.3):
        """
        Generalized encoder with configurable number of SAGEConv layers.
        Args:
            in_dim: input feature dimension
            hidden: hidden dimension size
            out: output embedding dimension
            num_layers: number of layers (>= 2)
            dropout: dropout probability
        """
        super().__init__()
        assert num_layers >= 2, "num_layers must be >= 2"

        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_dim, hidden))  # first layer

        for _ in range(num_layers - 2):  # middle layers (if any)
            self.convs.append(SAGEConv(hidden, hidden))

        self.convs.append(SAGEConv(hidden, out))  # last layer
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:  # no activation/dropout after last layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # node embeddings


class EdgeDecoder(nn.Module):
    def __init__(self, node_dim, edge_feat_dim, hidden=HIDDEN_DIM):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_feat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, h, edge_pairs, edge_attrs):
        # edge_pairs: (B, 2)
        src = edge_pairs[:, 0]
        dst = edge_pairs[:, 1]
        z = torch.cat([h[src], h[dst] - h[src], edge_attrs], dim=1)
        return torch.sigmoid(self.mlp(z)).view(-1)


class ModularityLoss(nn.Module):
    def __init__(self, in_dim, num_clusters):
        super().__init__()
        # Learnable projection: node embedding -> cluster logits
        self.proj = nn.Linear(in_dim, num_clusters)
        self.alpha = 0.8

    def forward(self, h, edge_index):
        N = h.size(0)
        m = edge_index.size(1)  # number of edges

        # Soft cluster assignment (probabilities)
        logits = self.proj(h)            # [N, num_clusters]
        S = F.softmax(logits, dim=1)     # soft cluster memberships

        # Degree and adjacency
        row, col = edge_index
        deg = torch.bincount(row, minlength=N).float()

        # Expected adjacency (null model)
        expected = torch.outer(deg, deg) / (2 * m)

        # Soft δ(c_i, c_j) ~ similarity in cluster assignment
        sim = torch.mm(S, S.t())  # [N, N]

        # Modularity Q
        A = torch.zeros(N, N, device=h.device)
        A[row, col] = 1
        # Q = (A - expected) * sim
        # Q = Q.sum() / (2 * m)
        loss = self.graph_contrastive_loss(h, h, sim, A)

        return loss  # minimize negative modularity

    def graph_contrastive_loss(self, v1, v2, assignment, adj, test_phase=False):
        if v1.shape[0] > 10000 and not test_phase:
            idx = torch.randperm(v1.shape[0])[:8000]
        else:
            idx = torch.arange(v1.shape[0])
        v1, v2, assignment = v1[idx], v2[idx], assignment[idx]
        adj = adj[idx, :][:, idx]
        v = (v1 + v2)/2
        sim = self.cosine_sim(v, v, 1)
        O = self.alpha * torch.matmul(assignment, assignment.T) + (1 - self.alpha) * adj
        n = assignment.shape[0]
        loss = torch.norm(O / O.sum(dim=1).clamp_min(0.01) - sim, 2, dim=1).mean()
        return loss

    def view_consistency(self, seq, adj, adj2, sparse=False):
        if adj2 is None:
            return 0
        feat1 = self.gcn2(self.gcn1(seq, adj[0]), adj[0])
        feat2 = self.gcn2(self.gcn1(seq, adj2[0]), adj2[0])
        view_consistency = torch.norm(feat1 - feat2, dim=1, p=2)
        return view_consistency * self.lamb

    def cosine_sim(self, x1, x2, eps=1e-15, temperature=1):
        w1 = x1.norm(p=2, dim=1, keepdim=True)
        w2 = x2.norm(p=2, dim=1, keepdim=True)
        return torch.matmul(x1, x2.t()) / ((w1 * w2.t()).clamp(min=eps) * temperature)


class WholeModel(nn.Module):
    def __init__(self, in_dim, edge_feat_dim):
        super().__init__()
        self.encoder = Encoder(in_dim=in_dim, num_layers=4)
        self.decoder = EdgeDecoder(node_dim=EMBED_DIM, edge_feat_dim=edge_feat_dim)
        self.Modularity = ModularityLoss(in_dim=EMBED_DIM, num_clusters=10)
        self.virtual_node = {}
    # def forward(self, data, edge_pairs, edge_attrs):
    #     h = self.encoder(data.x, data.edge_index)
    #     return h, self.decoder(h, edge_pairs, edge_attrs)


    def forward(self, data, edge_pairs, edge_attrs, graph_index=0, account_mem=None):
        """
        data: PyG Data object
        edge_pairs: candidate edges for prediction
        edge_attrs: edge features
        edge_mem: (N,) binary vector for node membership
        """
        h = self.encoder(data.x, data.edge_index)
        if account_mem is not None:
            if graph_index not in self.virtual_node:
                # Replace embeddings of "virtual" nodes with zeros or new learnable vectors
                mask = account_mem.bool()
                self.virtual_node[graph_index] = nn.Parameter(torch.zeros_like(h[mask]))
                h[mask] += self.virtual_node[graph_index]
                return h, self.decoder(h, edge_pairs, edge_attrs)
        return h, self.decoder(h, edge_pairs, edge_attrs)

    def choose_bce_loss_from_preds(self, y_pred, y_true):
        """
        If y_pred values are outside [0,1] (likely logits), use BCEWithLogitsLoss.
        If in [0,1], use BCELoss.
        Both expect same-shape tensors.
        """
        # small safety: bring to cpu numpy for quick check
        minval = float(y_pred.min().cpu().item())
        maxval = float(y_pred.max().cpu().item())
        if minval < -0.1 or maxval > 1.1:  # heuristics to detect logits
            return torch.nn.BCEWithLogitsLoss()
        else:
            return torch.nn.BCELoss()

    def consistency_loss(self, h1, h2):
        return F.mse_loss(h1, h2)

