# baseline_fixed_threshold.py
# Baseline: fixed threshold intervention (no RL)

import numpy as np
import pandas as pd
import os
from collections import deque

# ---------------------------
# Bank Environment (train/test data only for evaluation)
# ---------------------------
class BankEnv:
    def __init__(self, bank_df):
        self.df = bank_df.reset_index(drop=True)
        # precompute embedding column names if present
        self.emb_cols = [c for c in self.df.columns if c.startswith("emb_")]

    def compute_reward_for_batch_multi(self, actions, labels, amounts,
                                       eps=1e-8,
                                       reward_tp=10.0, reward_mon=3.0,
                                       penalty_fn=8.0,
                                       penalty_fp=1.0,
                                       reward_tn=0.5,
                                       penalty_mon_clean=0.2):
        labels = np.asarray(labels).astype(int)
        actions = np.asarray(actions).astype(int)
        amt = np.log(np.asarray(amounts, dtype=float) + eps)

        reward = np.zeros_like(actions, dtype=float)

        # Fraud cases
        fraud_mask = (labels == 1)
        reward[fraud_mask & (actions == 0)] = -penalty_fn * amt[fraud_mask & (actions == 0)]
        reward[fraud_mask & (actions == 1)] = reward_mon * amt[fraud_mask & (actions == 1)]
        reward[fraud_mask & (actions == 2)] = reward_tp * amt[fraud_mask & (actions == 2)]

        # Clean cases
        clean_mask = (labels == 0)
        reward[clean_mask & (actions == 0)] = reward_tn
        reward[clean_mask & (actions == 1)] = -penalty_mon_clean
        reward[clean_mask & (actions == 2)] = -penalty_fp

        return reward

# ---------------------------
# Evaluation function for fixed threshold
# ---------------------------
def evaluate_fixed_threshold(banks_dfs, threshold=0.5, margin_delta=0.1):
    results = []

    for b, df in banks_dfs.items():
        if "test_idx" not in df.columns:
            print(f"[Warning] Bank '{b}' missing test_idx. Skipping.")
            continue

        # Filter test set
        test_mask = (df["test_idx"].values == 1)
        if np.sum(test_mask) == 0:
            print(f"[Warning] Bank '{b}' has no test data. Skipping.")
            continue

        ps_test = df["p"].astype(float).values[test_mask]
        label_test = df["label"].astype(int).values[test_mask]
        amount_test = df["amount"].astype(float).values[test_mask]

        # env = BankEnv(df)

        # Map ps -> multi-class actions using threshold and margin
        lower = threshold - margin_delta
        upper = threshold + margin_delta
        actions = np.zeros_like(ps_test, dtype=int)
        actions[(ps_test >= lower) & (ps_test < upper)] = 1
        actions[ps_test >= upper] = 2

        # reward_vec = env.compute_reward_for_batch_multi(actions, label_test, amount_test)
        # avg_reward = float(np.mean(reward_vec))

        # Confusion matrix for Type I/II
        y_pred = (actions == 2).astype(int)
        y_true = label_test
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        TN = np.sum((y_pred == 0) & (y_true == 0))
        type_I = FP / (FP + TN + 1e-12)
        type_II = FN / (FN + TP + 1e-12)

        # Loss metrics
        total_loss = float(np.sum(label_test * amount_test))
        reduced_loss = float(np.sum(label_test * amount_test * (actions == 2).astype(int)))
        reduction = total_loss - reduced_loss
        reduction_ratio = reduction / (total_loss + 1e-8)

        results.append({
            "graph_name": b,
            "threshold": threshold,
            # "TP": int(TP), "FP": int(FP),
            # "FN": int(FN), "TN": int(TN),
            "Type_I_error(FPR)": float(type_I),
            "Type_II_error(FNR)": float(type_II),
            "Total_loss": total_loss,
            "intervention_loss": reduced_loss,
            "failure_loss": reduction,
            "failure_loss_ratio": reduction_ratio
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv("baseline_fixed_threshold_results.csv", index=False)
    print(df_res)
    return df_res

# ---------------------------
# Main / Usage
# ---------------------------
def main():
    graphs_name = ['US bank', 'Germany Bank', 'France Bank',
                   'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']

    banks = {}
    dataset_dir = "../dataset"
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(f"dataset directory '{dataset_dir}' not found. Place your .npz files there.")

    for graph_name in graphs_name:
        filepath = os.path.join(dataset_dir, f"{graph_name}_data_for_intervention.npz")
        if not os.path.isfile(filepath):
            raise RuntimeError(f"{filepath} not found. Make sure file names match.")
        with np.load(filepath, allow_pickle=True) as f:
            amount = f['amount']
            preds = f["prediction"]
            label = f["label"]
            train_idx_raw = f["train_idx"]
            edge_pair = f['edge_idx']
            test_idx_raw = f['test_idx']
            train_idx = np.zeros_like(preds, dtype=int)
            test_idx = np.zeros_like(preds, dtype=int)
            train_idx[train_idx_raw] = 1 if np.issubdtype(train_idx_raw.dtype, np.integer) else train_idx_raw.astype(int)
            test_idx[test_idx_raw] = 1 if np.issubdtype(test_idx_raw.dtype, np.integer) else test_idx_raw.astype(int)
            df = pd.DataFrame({"p": preds.astype(float)})
            df["label"] = label
            df["train_idx"] = train_idx.astype(int)
            df['u'] = edge_pair[:, 0]
            df['v'] = edge_pair[:, 1]
            df['amount'] = amount
            df["test_idx"] = test_idx.astype(int)
            banks[graph_name] = df

    print("Loaded banks:", list(banks.keys()))

    # evaluate baseline
    baseline_results = evaluate_fixed_threshold(banks, threshold=0.3974, margin_delta=0.1)
    print("Evaluation done.")


if __name__ == "__main__":
    main()
