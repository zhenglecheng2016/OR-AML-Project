from utils import test_eval
from model import *
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import numpy as np


class ARCDetector:
    def __init__(self, train_config, model_config, data):
        self.model_config = model_config
        self.train_config = train_config
        self.data = data
        self.model = ARC(**model_config).to(train_config['device'])

    def evaluate_model_cached(self, y_true, y_pred, threshold=0.5):
        y_pred = y_pred.detach().cpu().numpy()
        y_true = y_true.detach().cpu().numpy()
        if y_pred.min() < -0.1 or y_pred.max() > 1.1:
            # logits -> probs
            y_pred = 1.0 / (1.0 + np.exp(-y_pred))
        try:
            auc = roc_auc_score(y_true, y_pred)
            ap = average_precision_score(y_true, y_pred)
        except Exception:
            auc, ap = float("nan"), float("nan")
        type1, type2 = self.compute_type_errors(y_true, y_pred, threshold=threshold)
        return auc, ap, type1, type2

    def compute_type_errors(self, y_true, y_score, threshold=0.5, EPS=1e-8):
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

    def train(self):
        # Training
        # params = [{'params': self.model.parameters()}]
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.model_config['lr'], weight_decay=self.model_config['weight_decay'])
        results = []
        for e in range(self.train_config['epochs']):
            print(f"\n== Round {e} ==")
            for didx, train_data in enumerate(self.data['train']):
                self.model.train()
                train_graph = self.data['train'][didx]
                for iter in range(3):
                    residual_embed = self.model(train_graph)
                    train_idx = train_graph.edge_train_idx
                    loss = self.model.cross_attn.get_train_loss(residual_embed, train_graph.label, self.model_config['topk'])
                    query_scores = self.model.decoder(residual_embed, train_graph.edge_idx, train_graph.edge_attrs)
                    loss_fn = self.model.FocalLoss
                    f_loss = loss_fn(query_scores[train_idx], train_graph.edge_label[train_idx])
                    loss = loss + f_loss * 10
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                test_idx = train_graph.edge_test_idx
                test_data_name = self.train_config['testdsets'][didx].name
                auc, ap, type1, type2 = self.evaluate_model_cached(train_graph.edge_label[test_idx], query_scores[test_idx])
                print(f" Eval {test_data_name} [TEST]: AUC={auc:.4f}, AP={ap:.4f} Type1={type1:.4f}, Type2={type2:.4f}")
        print('Finish Training for {} epochs!'.format(self.train_config['epochs']))
        # Evaluation

        self.model.eval()
        for didx, test_data in enumerate(self.data['test']):
            test_graph = test_data
            # labels = test_graph.label
            # shot_mask = test_graph.shot_mask.bool()
            # shot_idx = test_graph.train_idx
            # shot_mask = torch.zeros_like(labels).cuda().long()
            # shot_mask[shot_idx] = 1
            # shot_mask = shot_mask.bool()
            # query_labels = labels[~shot_mask].to(self.train_config['device'])
            residual_embed = self.model(test_graph)
            test_idx = test_graph.edge_test_idx
            query_scores = self.model.decoder(residual_embed, test_graph.edge_idx, test_graph.edge_attrs)
            # query_scores = self.model.cross_attn.get_test_score(residual_embed, test_graph.train_idx,
            #                                                       test_graph.label)
            # test_score = test_eval(test_graph.edge_label[test_idx], query_scores[test_idx])
            # Store the test scores in the dictionary
            auc, ap, type1, type2 = self.evaluate_model_cached(test_graph.edge_label[test_idx], query_scores[test_idx])
            test_data_name = self.train_config['testdsets'][didx].name
            results.append({
                'Graph Name' : test_data_name,
                'AUROC': auc,
                'AUPRC': ap,
                'TYPE I': type1,
                'TYPE II': type2,
            })
        return results
