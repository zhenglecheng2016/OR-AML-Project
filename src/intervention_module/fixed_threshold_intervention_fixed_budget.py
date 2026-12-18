# baseline_fixed_threshold.py
# Baseline: fixed threshold intervention + fixed-budget evaluation (no RL)

import numpy as np
import pandas as pd
import os

# ---------------------------
# Evaluation function
# ---------------------------
def evaluate_fixed_threshold(
    banks_dfs,
    threshold=0.5,
    margin_delta=0.1,
    fixed_budget_ratio=0.01,  # 0.3%
):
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

        # ============================
        # Baseline threshold policy (for reference)
        # ============================
        lower = threshold - margin_delta
        upper = threshold + margin_delta
        actions_threshold = np.zeros_like(ps_test, dtype=int)
        actions_threshold[(ps_test >= lower) & (ps_test < upper)] = 1
        actions_threshold[ps_test >= upper] = 2

        # ============================
        # Fixed-budget intervention (top 0.3%)
        # ============================
        N = len(ps_test)
        budget_k = max(1, int(np.ceil(fixed_budget_ratio * N)))

        sorted_idx = np.argsort(-ps_test)  # descending by risk
        intervene_idx = sorted_idx[:budget_k]

        fixed_budget_threshold = ps_test[intervene_idx[-1]]

        actions_budget = np.zeros_like(ps_test, dtype=int)
        actions_budget[intervene_idx] = 2  # intervene only top-k

        # ============================
        # Loss computation (fixed budget)
        # ============================
        total_loss = float(np.sum(label_test * amount_test))
        intervention_loss = float(
            np.sum(label_test * amount_test * (actions_budget == 2).astype(int))
        )

        reduction = total_loss - intervention_loss
        reduction_ratio = reduction / (total_loss + 1e-8)

        # ============================
        # Type I / Type II errors (fixed budget)
        # ============================
        y_pred = (actions_budget == 2).astype(int)  # intervene -> fraud
        y_true = label_test

        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        TN = np.sum((y_pred == 0) & (y_true == 0))

        type_I = FP / (FP + TN + 1e-12)   # FPR
        type_II = FN / (FN + TP + 1e-12) # FNR

        results.append({
            "graph_name": b,

            # thresholds
            "baseline_threshold": float(threshold),
            "fixed_budget_threshold": float(fixed_budget_threshold),

            # budget
            "budget_ratio": fixed_budget_ratio,
            "num_interventions": int(budget_k),

            # losses
            "Total_loss": total_loss,
            "intervention_loss_fixed_budget": intervention_loss,
            "failure_loss": reduction,
            "failure_loss_ratio": reduction_ratio,

            # errors
            "TP": int(TP),
            "FP": int(FP),
            "FN": int(FN),
            "TN": int(TN),
            "Type_I_error(FPR)": float(type_I),
            "Type_II_error(FNR)": float(type_II),
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv("baseline_fixed_threshold_results.csv", index=False)

    print("\n===== BASELINE FIXED-BUDGET EVALUATION =====")
    print(df_res)
    print("===========================================\n")

    return df_res


# ---------------------------
# Main / Usage
# ---------------------------
def main():
    graphs_name = [
        'US bank', 'Germany Bank', 'France Bank',
        'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries'
    ]

    banks = {}
    dataset_dir = "../dataset"
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(f"dataset directory '{dataset_dir}' not found.")

    for graph_name in graphs_name:
        filepath = os.path.join(dataset_dir, f"{graph_name}_data_for_intervention_with_LP.npz")
        if not os.path.isfile(filepath):
            raise RuntimeError(f"{filepath} not found.")

        with np.load(filepath, allow_pickle=True) as f:
            amount = f['amount']
            preds = f["prediction"]
            label = f["label"]
            train_idx_raw = f["train_idx"]
            test_idx_raw = f['test_idx']
            edge_pair = f['edge_idx']

            train_idx = np.zeros_like(preds, dtype=int)
            test_idx = np.zeros_like(preds, dtype=int)
            train_idx[train_idx_raw] = 1 if np.issubdtype(train_idx_raw.dtype, np.integer) else train_idx_raw.astype(int)
            test_idx[test_idx_raw] = 1 if np.issubdtype(test_idx_raw.dtype, np.integer) else test_idx_raw.astype(int)

            df = pd.DataFrame({"p": preds.astype(float)})
            df["label"] = label
            df["train_idx"] = train_idx.astype(int)
            df["test_idx"] = test_idx.astype(int)
            df["u"] = edge_pair[:, 0]
            df["v"] = edge_pair[:, 1]
            df["amount"] = amount

            banks[graph_name] = df

    print("Loaded banks:", list(banks.keys()))

    # ============================
    # Evaluate baseline
    # ============================
    evaluate_fixed_threshold(
        banks,
        threshold=0.6154,
        margin_delta=0.1,
        fixed_budget_ratio=0.01
    )

    print("Baseline evaluation done.")


if __name__ == "__main__":
    main()
