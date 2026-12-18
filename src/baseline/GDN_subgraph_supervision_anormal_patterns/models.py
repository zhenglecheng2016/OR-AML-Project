import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from random import sample

class SGC(nn.Module):

    def __init__(self, in_feature, out_feature):
        super(SGC, self).__init__()
        self.fc1 = nn.Linear(in_feature, 512)
        self.out = nn.Linear(512, out_feature)
        self.size_z = 512
        self.size_h = 128
        self.attention = nn.Sequential(
            nn.Linear(self.size_z, self.size_h),
            nn.Tanh(),
            nn.Linear(self.size_h, 1)
        )
        self.prediction = nn.Sequential(
            nn.Linear(self.size_z, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.fc1(x)
        x = self.out(x)
        return x


    def bagCalculation(self, features, pos_subgraph_mask, neg_subgraph_mask, device):
        z = self.fc1(features)
        a = self.attention(z)
        prob_init = self.prediction(z)

        pred_pos_output, pred_neg_output = [], []
        pos_sub_embed, neg_sub_embed = [], []
        for pos_s, neg_s in zip(pos_subgraph_mask, neg_subgraph_mask):  # normalizing attention weights in one subgraph
            # computing new probs with attention weights
            w_pos, pred_pos = a[pos_s], prob_init[pos_s]
            w_neg, pred_neg = a[neg_s], prob_init[neg_s]
            w_pos_normalized, w_neg_normalized = map(lambda x: F.softmax(x, dim=0), [w_pos, w_neg])
            pred_pos_new = torch.matmul(w_pos_normalized.view(-1), pred_pos).tolist()
            pred_neg_new = torch.matmul(w_neg_normalized.view(-1), pred_neg).tolist()
            pred_pos_output.append(pred_pos_new)
            pred_neg_output.append(pred_neg_new)
            # computing new embeddings for contrastive loss
            z_pos_sub, z_neg_sub = z[pos_s], z[neg_s]
            z_pos_final, z_neg_final = torch.mul(w_pos_normalized, z_pos_sub).sum(dim=0), torch.mul(w_neg_normalized, z_neg_sub).sum(dim=0)
            pos_sub_embed.append(z_pos_final.tolist())
            neg_sub_embed.append(z_neg_final.tolist())

        pos_output, neg_output = torch.tensor(pred_pos_output), torch.tensor(pred_neg_output)
        pred_subgraph = torch.cat((pos_output, neg_output), dim=0).to(device)
        pred_subgraph.requires_grad = True
        pos_sub_embed = torch.tensor(pos_sub_embed, requires_grad=True).to(device)
        neg_sub_embed = torch.tensor(neg_sub_embed, requires_grad=True).to(device)

        return pred_subgraph, pos_sub_embed, neg_sub_embed


    def lossCalculation(self, pred, subgraph_label, pos_embeds, neg_embeds, temperature, l_hyper, device):

        return nll_loss(pred, subgraph_label) + l_hyper * contra_loss(pos_embeds, neg_embeds, temperature, device)


def nll_loss(pred, subgraph_label):
    # loss_nll = nn.CrossEntropyLoss()
    loss_nll = nn.BCEWithLogitsLoss()
    # print(subgraph_label.device)
    # input('...')
    l1 = loss_nll(pred, subgraph_label.reshape(-1, 1))
    # print(l1.requires_grad)

    # input('...')
    return l1


def contra_loss(pos_embeds, neg_embeds, temperature, device):
    len1 = pos_embeds.shape[0]
    len2 = neg_embeds.shape[0]
    loss_contra = nn.CrossEntropyLoss()
    embeds = F.normalize(torch.cat((pos_embeds, neg_embeds), dim=0), dim=1)
    similarity_matrix = torch.matmul(embeds, embeds.T)
    index = torch.nonzero(torch.ones((len1 + len2, len1 + len2)) - torch.eye(len1 + len2))
    ind_neg = [i for i in range(len1, len1 + len2)]
    # print(ind_neg)
    r = torch.cat([similarity_matrix[i, [j] + ind_neg].unsqueeze(0) for i, j in index], dim=0)
    r = r / temperature
    '''
    aaa
    '''
    label = torch.zeros(r.shape[0], dtype=torch.long).to(device)
    return loss_contra(r, label)


class SubGraphLoader():
    def __init__(self, subs_labeled, batch_size, label, device):
        pos_subs = []
        neg_subs = []
        self.pos_label = []
        self.neg_label = []
        for subgraph in subs_labeled:
            subgraph_label = label[subgraph].float().mean()
            if subgraph_label > 0.1:
                pos_subs.append(subgraph)
                self.pos_label.append(1.0)
                # self.pos_label.append(subgraph_label)
            elif subgraph_label == 0.0:
                neg_subs.append(subgraph)
                self.neg_label.append(0.0)
                # self.neg_label.append(subgraph_label)
            else:
                continue
        self.pos_subs = pos_subs
        self.neg_subs = neg_subs
        self.bs = batch_size
        self.device = device
        self.neg_label = torch.tensor(self.neg_label).float()
        self.pos_label = torch.tensor(self.pos_label).float()
        # self.label = label

    def __len__(self):
        return len(self.pos_subs)

    def getBatch(self):
        # np.random.shuffle(self.pos_subs)
        pos_indices = sample(range(len(self.pos_subs)), self.bs // 2)
        pos_subs_selected = [self.pos_subs[idx] for idx in pos_indices]
        neg_indices = sample(range(len(self.neg_subs)), self.bs // 2)
        neg_subs_selected = [self.neg_subs[idx] for idx in neg_indices]
        label = torch.cat([self.pos_label[pos_indices], self.neg_label[neg_indices]]).to(self.device)
        return pos_subs_selected, neg_subs_selected, label
