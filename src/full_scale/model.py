import torch.nn as nn
import torch
from torch_geometric.nn import SAGEConv
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED_DIM = 512
HIDDEN_DIM = 512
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
        # self.convs.append(SAGEConv(in_dim, hidden))  # first layer

        for _ in range(num_layers):  # middle layers (if any)
            self.convs.append(nn.Linear(in_dim, hidden))

        self.output = nn.Linear(hidden * num_layers, out)  # last layer
        # self.dropout = dropout

    def forward(self, x_list):
        h_list = []
        for i, layer in enumerate(self.convs):
            x = F.relu(x_list[i])
            h_list.append(layer(x))
        h_list = torch.cat(h_list, dim=1)
        output = self.output(h_list)
        return output  # node embeddings

#
# class Encoder(nn.Module):
#     def __init__(self, in_dim, hidden=HIDDEN_DIM, out=EMBED_DIM, num_layers=2, dropout=0.3):
#         """
#         Generalized encoder with configurable number of SAGEConv layers.
#         Args:
#             in_dim: input feature dimension
#             hidden: hidden dimension size
#             out: output embedding dimension
#             num_layers: number of layers (>= 2)
#             dropout: dropout probability
#         """
#         super().__init__()
#         assert num_layers >= 2, "num_layers must be >= 2"
#
#         self.convs = nn.ModuleList()
#         self.convs.append(SAGEConv(in_dim, hidden))  # first layer
#
#         for _ in range(num_layers - 2):  # middle layers (if any)
#             self.convs.append(SAGEConv(hidden, hidden))
#
#         self.convs.append(SAGEConv(hidden, out))  # last layer
#         self.dropout = dropout
#
#     def forward(self, x, edge_index):
#         for i, conv in enumerate(self.convs):
#             x = conv(x, edge_index)
#             if i < len(self.convs) - 1:  # no activation/dropout after last layer
#                 x = F.relu(x)
#                 x = F.dropout(x, p=self.dropout, training=self.training)
#         return x  # node embeddings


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
        src = edge_pairs[0, :]
        dst = edge_pairs[1, :]
        z = torch.cat([h[src], h[dst] - h[src], edge_attrs], dim=1)
        return torch.sigmoid(self.mlp(z)).view(-1)


class ModularityLoss(nn.Module):
    def __init__(self, in_dim, num_clusters):
        super().__init__()
        # Learnable projection: node embedding -> cluster logits
        self.proj = nn.Linear(in_dim, num_clusters)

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
        Q = (A - expected) * sim
        Q = Q.sum() / (2 * m)

        return -Q  # minimize negative modularity

    # def mincut_pool_loss(self, h, edge_index, lambda_orth: float = 0.000001, eps: float = 1e-9):
    def mincut_pool_loss(self, h, edge_index, lambda_orth: float = 0.0001, eps: float = 1e-9):
        """
        Differentiable MinCut-style loss for soft assignments.
        L = - trace(S^T A S) / trace(S^T D S) + λ * ||S^T S - I||_F^2
        """

        N = h.size(0)

        logits = self.proj(h)  # [N, num_clusters]
        S = F.softmax(logits, dim=1)  # soft cluster memberships

        row, col = edge_index
        A = torch.zeros(N, N, device=h.device)
        A[row, col] = 1

        d = A.sum(dim=1)
        D = torch.diag(d)

        S_t_A_S = S.t() @ A @ S
        numerator = torch.trace(S_t_A_S)
        denominator = torch.trace(S.t() @ D @ S) + eps

        loss_mincut = - numerator / denominator

        # orthogonality regularizer
        K = S.size(1)
        I = torch.eye(K, device=S.device, dtype=S.dtype)
        # orth_err = torch.norm(S.t() @ S - I, p='fro') ** 2
        # orth_err = torch.norm(S.t() @ S - I, p=1)
        SS = S.t() @ S
        orth_err = torch.norm(SS - I, p=2, dim=1).sum()

        total_loss = loss_mincut + lambda_orth * orth_err
        # total_loss = loss_mincut
        return total_loss, {
            "loss_mincut": loss_mincut.detach(),
            "orth_err": orth_err.detach(),
            "numerator": numerator.detach(),
            "denominator": denominator.detach(),
        }

    def mincut_pool_loss_sparse(self, h, edge_index, lambda_orth: float = 1e-4, eps: float = 1e-9):
        """
        Differentiable MinCut-style loss for soft assignments (sparse version).
        L = - trace(S^T A S) / trace(S^T D S) + λ * ||S^T S - I||_F^2
        """

        N = h.size(0)
        logits = self.proj(h)  # [N, num_clusters]
        S = F.softmax(logits, dim=1)  # soft cluster memberships [N, K]
        K = S.size(1)

        row, col = edge_index

        # --- Compute trace(S^T A S) efficiently ---
        # trace(S^T A S) = sum_{(i,j) in E} (S_i ⋅ S_j)
        edge_sim = (S[row] * S[col]).sum(dim=0)
        # edge_sim = torch.matmul(S[row].T,S[col]).sum(dim=1)
        numerator = edge_sim.sum()

        # --- Compute trace(S^T D S) efficiently ---
        # D_ii = degree(i)
        deg = torch.bincount(row, minlength=N).float().to(S.device)
        S_sq = (S ** 2).sum(dim=1)
        denominator = (deg * S_sq).sum() + eps

        loss_mincut = -numerator / denominator

        # --- Orthogonality regularization ---
        I = torch.eye(K, device=S.device, dtype=S.dtype)
        SS = S.t() @ S
        # orth_err = torch.norm(SS - I, p='fro') ** 2
        orth_err = torch.norm(SS - I, p=2, dim=1).sum()

        total_loss = loss_mincut + lambda_orth * orth_err

        return total_loss, {
            "loss_mincut": loss_mincut.detach(),
            "orth_err": orth_err.detach(),
            "numerator": numerator.detach(),
            "denominator": denominator.detach(),
        }


    def soft_cut_loss(self, h, edge_index, balanced: bool = True, eps: float = 1e-9):
        """
        Soft-membership differentiable graph cut:
          cut(p) = Σ_ij A_ij * p_i * (1 - p_j)
        Optionally normalized like:
          ncut(p) = cut(p) / (vol(p) * (1 - vol(p)/vol_total))
        """
        N = h.size(0)

        logits = self.proj(h)            # [N, num_clusters]
        p = F.softmax(logits, dim=1)     # soft cluster memberships

        row, col = edge_index
        A = torch.zeros(N, N, device=h.device)
        A[row, col] = 1

        # assert A.dim() == 2 and A.size(0) == A.size(1)
        # N = A.size(0)
        # assert p.dim() == 1 and p.size(0) == N

        d = A.sum(dim=1)
        vol_total = d.sum()

        # cut = p^T A 1 - p^T A p
        ones = torch.ones(N, device=A.device, dtype=A.dtype)
        cut = (p.T @ (A @ ones)).sum() - (p.T @ (A @ p)).sum()
        vol_p = (d * p).sum()

        if not balanced:
            return cut, {"cut": cut.detach(), "vol_p": vol_p.detach(), "vol_total": vol_total.detach()}

        denom = vol_p * (1.0 - vol_p / (vol_total + eps)) + eps
        ncut = cut / denom
        return ncut, {"ncut": ncut.detach(), "cut": cut.detach(), "vol_p": vol_p.detach(),
                      "vol_total": vol_total.detach()}



class WholeModel(nn.Module):
    def __init__(self, in_dim, edge_feat_dim, h_list=None):
        super().__init__()
        self.encoder = Encoder(in_dim=in_dim, num_layers=3)
        self.decoder = EdgeDecoder(node_dim=EMBED_DIM, edge_feat_dim=edge_feat_dim)
        self.Modularity = ModularityLoss(in_dim=EMBED_DIM, num_clusters=500)
        self.virtual_node = {}
        if h_list is not None:
            num = len(h_list)
            for i in range(num):
                if h_list[i] is not None:
                    self.virtual_node[i] = nn.Parameter(h_list[i])

    def forward(self, data, edge_attrs, graph_index=0, account_mem=None):
        """
        data: PyG Data object
        edge_attrs: edge features
        edge_mem: (N,) binary vector for node membership
        """
        h = self.encoder(data.x_list)
        # h = self.encoder(data.x, data.edge_idx.T)
        # h = self.encoder(data.x_list)
        # if account_mem is not None:
        #     if graph_index not in self.virtual_node:
        #         # Replace embeddings of "virtual" nodes with zeros or new learnable vectors
        #         # print('Virtual node not present in the graph!!!')
        #         # index = torch.where(account_mem != graph_index)[0]
        #         self.virtual_node[graph_index] = nn.Parameter(torch.zeros_like(h))
        #     #     # h[index] += self.virtual_node[graph_index][index]
        #     #     # h[index] += self.virtual_node[graph_index][index]
        #     #     h += self.virtual_node[graph_index]
        #     #     # h_tilde = h.clone()
        #     #     # h_tilde[index] = h[index] + self.virtual_node[graph_index][index]
        #     #     return h, self.decoder(h, data.edge_idx.T, edge_attrs)
        #     # else:
        #     # #     # print('Virtual node already present in the graph!!!')
        #     # #     index = torch.where(account_mem != graph_index)[0]
        #     # #     h[index] += self.virtual_node[graph_index][index]
        #     #     h += self.virtual_node[graph_index]
        return h, self.decoder(h, data.edge_idx.T, edge_attrs)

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


    def FocalLoss(self, p, targets, alpha=0.9, gamma=4.0, reduction='mean'):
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
