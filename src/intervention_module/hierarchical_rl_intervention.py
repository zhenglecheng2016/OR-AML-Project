# hierarchical_rl_intervention.py
# Mini-batch DQN with 3-class per-sample interventions (0=no,1=monitor,2=intervene)

import math
from collections import deque
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

# ---------------------------
# Bank Environment (train-only, batch sampling)
# ---------------------------
class BankEnv:
    def __init__(self, bank_df, suspicious_alpha=0.6, cost_per_intervention=1.0, seed=None):
        self.df = bank_df.reset_index(drop=True)
        self.alpha = suspicious_alpha
        self.beta = cost_per_intervention
        self.rng = np.random.RandomState(seed)

        # indices of training edges (train_idx == 1)
        if "train_idx" not in self.df.columns:
            raise ValueError("bank_df must contain 'train_idx' column")
        self.train_indices = np.where(self.df["train_idx"].values == 1)[0]
        if len(self.train_indices) == 0:
            raise ValueError("Bank has no training edges!")

        # precompute embedding column names if present
        self.emb_cols = [c for c in self.df.columns if c.startswith("emb_")]

    def sample_batch(self, batch_size):
        """Sample a mini-batch ONLY from training edges."""
        idxs = self.rng.choice(self.train_indices, size=batch_size, replace=True)
        rows = self.df.iloc[idxs]
        ps = rows["p"].astype(float).values  # shape [B]
        vs = rows.get("v", np.zeros(len(ps))).values
        us = rows.get("u", np.zeros(len(ps))).values
        label = rows["label"].values
        amount = rows["amount"].astype(float).values
        return {"p": ps, "v": vs, "u": us, 'label': label, 'amount': amount}

    def compute_reward_for_batch_multi(self, actions, labels, amounts,
                                       eps=1e-8,
                                       # reward_tp=12.5,   # 10.0
                                       # reward_mon=1.0,  # 3.0
                                       # penalty_fn=12.5,  # missed fraud, 10.0
                                       # penalty_fp=1.0,  # false intervention, 1.0
                                       # reward_tn=0.5,  # 0.5
                                       # penalty_mon_clean=0.5): # 0.2):
                                       reward_tp=10.0,  # 10.0
                                       reward_mon=3.0,  # 3.0
                                       penalty_fn=10.0,  # missed fraud, 10.0
                                       penalty_fp=1.0,  # false intervention, 1.0
                                       reward_tn=0.5,  # 0.5
                                       penalty_mon_clean=0.2):  # 0.2):

        """
        Multi-action reward:
          actions: array [B] values in {0,1,2}
          labels:  array [B] values in {0,1}
          amounts: array [B] (positive)
        Returns reward vector shape [B]
        """
        labels = np.asarray(labels).astype(int)
        actions = np.asarray(actions).astype(int)
        amt = np.log(np.asarray(amounts, dtype=float) + eps)

        reward = np.zeros_like(actions, dtype=float)

        # Fraud cases (label==1)
        fraud_mask = (labels == 1)
        # FN: label=1 & action==0
        mask = fraud_mask & (actions == 0)
        reward[mask] = -penalty_fn * amt[mask]
        # Monitor fraud: label=1 & action==1
        mask = fraud_mask & (actions == 1)
        reward[mask] = reward_mon * amt[mask]
        # Intervene fraud: label=1 & action==2
        mask = fraud_mask & (actions == 2)
        reward[mask] = reward_tp * amt[mask]

        # Clean cases (label==0)
        clean_mask = (labels == 0)
        # TN: label=0 & action==0
        mask = clean_mask & (actions == 0)
        reward[mask] = reward_tn
        # Monitor clean: label=0 & action==1
        mask = clean_mask & (actions == 1)
        reward[mask] = -penalty_mon_clean
        # Intervene clean (FP): label=0 & action==2
        mask = clean_mask & (actions == 2)
        reward[mask] = -penalty_fp

        return reward

## r_a(Y_{uv}) * log(amount_{uv})
## r_a(Y_{uv}) =

# ---------------------------
# Local PyTorch DQN Agent (still selects a threshold index)
# ---------------------------
class LocalDQNAgent(nn.Module):
    def __init__(self, threshold_values, lr=1e-3, gamma=0.95, epsilon=0.2, seed=None, device=None):
        super().__init__()
        self.threshold_values = np.array(threshold_values)
        self.n_actions = len(threshold_values)  # agent selects a threshold index
        torch.manual_seed(seed)
        np.random.seed(seed if seed is not None else 0)
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.RandomState(seed)
        self.device = device or torch.device("cpu")

        # simple MLP mapping state (mean_p, std_p, current_idx) -> Q-values over thresholds
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, self.n_actions)
        ).to(self.device)

        self.optimizer = optim.Adam(self.parameters(), lr=lr)

    def forward(self, x):
        return self.net(x)

    def state_tensor(self, ps_batch, current_idx):
        mean_p = float(np.mean(ps_batch)) if len(ps_batch) > 0 else 0.0
        std_p = float(np.std(ps_batch)) if len(ps_batch) > 0 else 0.0
        arr = np.array([mean_p, std_p, float(current_idx)], dtype=np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0)

    def select_action(self, state_tensor):
        if np.random.rand() < self.epsilon:
            return int(self.rng.randint(self.n_actions))
        with torch.no_grad():
            qvals = self.forward(state_tensor)  # shape [1, n_actions]
            qvals = qvals.cpu().numpy()[0]
        return int(np.argmax(qvals))

    def action_distribution(self, state_tensor, tau=1.0):
        with torch.no_grad():
            q = self.forward(state_tensor).cpu().numpy()[0]
        exps = np.exp((q - np.max(q)) / max(tau, 1e-6))
        probs = exps / (np.sum(exps) + 1e-12)
        return probs

    def update(self, s_tensor, action_idx, reward_tensor, s_next_tensor):
        self.optimizer.zero_grad()

        qvals = self.forward(s_tensor)[0]           # shape [n_actions]
        qval = qvals[action_idx].unsqueeze(0)       # shape [1]

        with torch.no_grad():
            q_next = torch.max(self.forward(s_next_tensor)[0]).unsqueeze(0)  # shape [1]

        # Ensure reward_tensor is a 1-dim tensor
        if not isinstance(reward_tensor, torch.Tensor):
            reward_tensor = torch.tensor([float(reward_tensor)], dtype=torch.float32, device=self.device)
        else:
            reward_tensor = reward_tensor.to(self.device).view(1)

        target = reward_tensor + self.gamma * q_next  # shape [1]

        loss = F.mse_loss(qval, target)
        loss.backward()
        self.optimizer.step()


# ---------------------------
# Global Coordinator
# ---------------------------
class GlobalCoordinator:
    def __init__(self, bank_names, eta_g=0.1, weights=None):
        self.bank_names = bank_names
        self.eta_g = eta_g
        if weights is None:
            self.weights = {b: 1.0 for b in bank_names}
        else:
            self.weights = weights
        self.thresholds = {b: 0.5 for b in bank_names}

    def compute_consensus(self):
        total_w = sum(self.weights.values())
        weighted = sum(self.weights[b] * self.thresholds[b] for b in self.bank_names)
        return weighted / total_w if total_w > 0 else 0.5

    def soft_update_thresholds(self):
        tau = self.compute_consensus()
        for b in self.bank_names:
            self.thresholds[b] += self.eta_g * (tau - self.thresholds[b])
        return self.thresholds

    def nudge_local_threshold(self, agent: LocalDQNAgent, current_idx: int):
        consensus = self.compute_consensus()
        nearest = int(np.argmin(np.abs(agent.threshold_values - consensus)))
        new_idx = int(round((1 - self.eta_g) * current_idx + self.eta_g * nearest))
        return max(0, min(agent.n_actions - 1, new_idx))


# ---------------------------
# KL divergence helper
# ---------------------------
def kl_divergence(p, q):
    p = np.asarray(p) + 1e-12
    q = np.asarray(q) + 1e-12
    return np.sum(p * np.log(p / q))


# ---------------------------
# Training loop (mini-batch) — updated to multi-action mapping
# ---------------------------
def train_hierarchical(
        banks_dfs,
        episodes=200,
        steps_per_episode=200,
        batch_size=64,
        threshold_values=None,
        suspicious_alpha=0.6,
        cost_per_intervention=0.5,
        beta_kl=0.1,
        eta_g=0.05,
        log_every=10,
        seed=0,
        device=None,
        margin_delta=0.05,   # margin around chosen threshold for "monitor" action
):
    device = device or torch.device("cpu")
    rng = np.random.RandomState(seed)
    bank_names = list(banks_dfs.keys())

    # create envs (train-only sampling)
    envs = {}
    for i, b in enumerate(bank_names):
        envs[b] = BankEnv(banks_dfs[b], suspicious_alpha=suspicious_alpha,
                          cost_per_intervention=cost_per_intervention, seed=seed + i)

    # threshold values
    if threshold_values is None:
        # threshold_values = np.linspace(0.1, 0.9, 18)
        threshold_values = np.linspace(0.10, 0.90, 100)

        # create agents (they still choose thresholds)
    agents = {}
    for i, b in enumerate(bank_names):
        agents[b] = LocalDQNAgent(threshold_values, lr=5e-4, gamma=0.95,
                                  epsilon=0.15, seed=seed + i * 10, device=device).to(device)

    # current threshold idx
    cur_threshold_idx = {b: int(len(threshold_values) // 2) for b in bank_names}

    # global coordinator
    weights = {b: max(1, len(banks_dfs[b])) for b in bank_names}
    coord = GlobalCoordinator(bank_names, eta_g=eta_g, weights=weights)
    for b in bank_names:
        coord.thresholds[b] = threshold_values[cur_threshold_idx[b]]

    # recent p buffer
    recent_ps = {b: deque(maxlen=600) for b in bank_names}

    history = {"episode": [], "bank": [], "avg_reward": []}

    for ep in range(1, episodes + 1):
        ep_rewards = {b: [] for b in bank_names}

        for step in range(steps_per_episode):
            for b in bank_names:
                agent = agents[b]
                env = envs[b]

                # ---- sample mini-batch from training edges ----
                batch = env.sample_batch(batch_size)
                ps, label, amount = batch["p"], batch["label"], batch["amount"]
                recent_ps[b].extend(list(ps))

                # aggregated state tensor for the batch
                s_tensor = agent.state_tensor(ps, cur_threshold_idx[b])

                # select action (threshold index)
                action_idx = agent.select_action(s_tensor)
                chosen_threshold = agent.threshold_values[action_idx]

                # ---- map ps -> multi-class actions using margin_delta ----
                # 0: no-action, 1: monitor, 2: intervene
                lower = chosen_threshold - margin_delta
                upper = chosen_threshold + margin_delta
                actions = np.zeros_like(ps, dtype=int)
                # monitor: between lower and upper
                actions[(ps >= lower) & (ps < upper)] = 1
                # intervene: p >= upper
                actions[ps >= upper] = 2
                # note: if lower < 0, treat accordingly; np comparisons handle it

                # compute vectorized multi-action reward per sample and reduce to scalar (mean)
                reward_vec = env.compute_reward_for_batch_multi(actions, label, amount)
                reward_scalar = float(np.mean(reward_vec))

                # KL coupling (periodic)
                if step % 10 == 0:
                    local_dist = agent.action_distribution(s_tensor)
                    consensus_idx = int(np.argmin(np.abs(agent.threshold_values - coord.compute_consensus())))
                    global_dist = np.zeros_like(local_dist)
                    global_dist[consensus_idx] = 1.0
                    kl = kl_divergence(local_dist, global_dist)
                    reward_scalar -= beta_kl * kl

                # next state (we reuse same ps as next aggregated state but with updated idx)
                s_next_tensor = agent.state_tensor(ps, action_idx)

                # DQN update (shape-safe)
                reward_tensor = torch.tensor(reward_scalar, dtype=torch.float32, device=device)
                agent.update(s_tensor.to(device), action_idx, reward_tensor, s_next_tensor.to(device))

                # adopt threshold for next step
                cur_threshold_idx[b] = action_idx
                coord.thresholds[b] = agent.threshold_values[action_idx]

                ep_rewards[b].append(reward_scalar)

            # global coordinator (soft nudge)
            if step % 50 == 0:
                coord.soft_update_thresholds()
                for b in bank_names:
                    suggested_idx = coord.nudge_local_threshold(agents[b], cur_threshold_idx[b])
                    if rng.rand() < 0.5:
                        cur_threshold_idx[b] = suggested_idx
                        coord.thresholds[b] = agents[b].threshold_values[suggested_idx]

        # logging end of episode
        avg_rewards = {b: np.mean(ep_rewards[b]) if len(ep_rewards[b]) > 0 else 0.0 for b in bank_names}
        if ep % log_every == 0 or ep == 1:
            print(f"Episode {ep}/{episodes} avg_rewards: " + ", ".join([f"{b}:{avg_rewards[b]:.4f}" for b in bank_names]) + f", Overall: {np.mean([avg_rewards[b] for b in bank_names]):.4f}")

        for b in bank_names:
            history["episode"].append(ep)
            history["bank"].append(b)
            history["avg_reward"].append(avg_rewards[b])

    # ---------------------------
    # Evaluation on TEST SET (after training)
    # ---------------------------
    eval_results = []

    for b in bank_names:
        df = banks_dfs[b]

        test_mask = (df["test_idx"].values == 1)
        if np.sum(test_mask) == 0:
            print(f"[Warning] Bank '{b}' has no test data. Skipping.")
            continue

        ps_test = df["p"].astype(float).values[test_mask]
        label_test = df["label"].values[test_mask]
        amount_test = df["amount"].astype(float).values[test_mask]

        # Final threshold learned by the agent
        agent = agents[b]
        final_idx = cur_threshold_idx[b]
        final_threshold = agent.threshold_values[final_idx]

        # ---- 1. Baseline loss (no intervention)
        total_loss = float(np.sum(label_test * amount_test))

        # ---- 2. Loss under intervention
        # Map test ps -> actions using final_threshold and margin_delta
        lower = final_threshold - margin_delta
        upper = final_threshold + margin_delta
        actions_test = np.zeros_like(ps_test, dtype=int)
        actions_test[(ps_test >= lower) & (ps_test < upper)] = 1
        actions_test[ps_test >= upper] = 2

        # reduced_loss counts only fully intervened (action==2)
        reduced_loss = float(np.sum(label_test * amount_test * (actions_test == 2).astype(int)))

        reduction = total_loss - reduced_loss
        reduction_ratio = reduction / (total_loss + 1e-8)

        eval_results.append({
            "graph_name": b,
            "threshold": float(final_threshold + margin_delta),
            "Total_loss": float(total_loss),
            "intervention_loss": float(reduced_loss),
            "failure_loss": float(reduction),
            "failure_loss_ratio": float(reduction_ratio),
        })

    pd.DataFrame(eval_results).to_csv("intervention_results.csv", index=False)

    print("\n===== TEST SET EVALUATION =====")
    for r in eval_results:
        b = r['graph_name']
        print(
            f"{b}: threshold={r['threshold']:.3f}, "
            f"baseline_loss={r['Total_loss']:.2f}, "
            f"intervention_loss={r['intervention_loss']:.2f}, "
            f"failure_loss={r['failure_loss']:.2f} "
            f"({r['failure_loss_ratio'] * 100:.2f}%)"
        )
    print("================================\n")
    compute_type_I_II_errors(banks_dfs, agents, cur_threshold_idx, margin_delta)
    return agents, coord, history, eval_results


def compute_type_I_II_errors(banks_dfs, agents, cur_threshold_idx, margin_delta=0.05):
    """
    Compute Type I and Type II errors for each bank's TEST SET.

    Type I Error  = FP / (FP + TN)
    Type II Error = FN / (FN + TP)

    Uses the final learned threshold AND the same margin-based 3-class policy:
        - action=0: no action
        - action=1: monitor
        - action=2: intervene
    For error computation:
        • Intervene (action=2) => predicted FRAUD
        • No-action OR monitor (0 or 1) => predicted NON-FRAUD
    """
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

        # Learned threshold
        agent = agents[b]
        final_idx = cur_threshold_idx[b]
        final_threshold = agent.threshold_values[final_idx]

        # Apply same 3-class logic
        lower = final_threshold - margin_delta
        upper = final_threshold + margin_delta
        actions = np.zeros_like(ps_test, dtype=int)
        actions[(ps_test >= lower) & (ps_test < upper)] = 1
        actions[ps_test >= upper] = 2

        # Convert to binary predictions:
        #   intervene==2 -> predict fraud (1)
        #   monitor/no-action (0,1) -> predict clean (0)
        y_pred = (actions == 2).astype(int)
        y_true = label_test

        # Confusion matrix elements
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        TN = np.sum((y_pred == 0) & (y_true == 0))

        type_I = FP / (FP + TN + 1e-12)
        type_II = FN / (FN + TP + 1e-12)

        results.append({
            "graph_name": b,
            "threshold": float(final_threshold),
            "TP": int(TP), "FP": int(FP),
            "FN": int(FN), "TN": int(TN),
            "Type_I_error(FPR)": float(type_I),
            "Type_II_error(FNR)": float(type_II),
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv("type_I_II_results.csv", index=False)
    print("\n===== TYPE I / TYPE II TEST SET ERRORS =====")
    print(df_res)
    print("============================================\n")

    return results



# ---------------------------
# Example main / usage (unchanged except calling updated train_hierarchical)
# ---------------------------
def main():
    graphs_name = ['US bank', 'Germany Bank', 'France Bank',
                   'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']

    banks = {}
    dataset_dir = "../dataset"
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(f"dataset directory '{dataset_dir}' not found. Place your .npz files there.")

    for graph_name in graphs_name:
        # filepath = os.path.join(dataset_dir, f"{graph_name}_data_for_intervention.npz")
        filepath = os.path.join(dataset_dir, f"{graph_name}_data_for_intervention_with_LP.npz")
        if not os.path.isfile(filepath):
            raise RuntimeError(f"{filepath} not found. Make sure file names match.")
        with np.load(filepath, allow_pickle=True) as f:
            amount = f['amount']
            preds = f["prediction"]
            label = f["label"]
            train_idx_raw = f["train_idx"]
            edge_pair = f['edge_idx']
            test_idx_raw = f['test_idx']
            # ensure train_idx and test_idx are 0/1 masks
            train_idx = np.zeros_like(preds, dtype=int)
            test_idx = np.zeros_like(preds, dtype=int)
            train_idx[train_idx_raw] = 1 if np.issubdtype(train_idx_raw.dtype, np.integer) else train_idx_raw.astype(int)
            test_idx[test_idx_raw] = 1 if np.issubdtype(test_idx_raw.dtype, np.integer) else test_idx_raw.astype(int)
            account_to_idx = f.get('account_to_idx', None)
            idx_to_account = f.get('idx_to_account', None)
            df = pd.DataFrame({"p": preds.astype(float)})
            df["label"] = label
            df["train_idx"] = train_idx.astype(int)
            df['u'] = edge_pair[:, 0]
            df['v'] = edge_pair[:, 1]
            df['amount'] = amount
            df["test_idx"] = test_idx.astype(int)
            # attach optional mappings
            df.account_to_idx = account_to_idx
            df.idx_to_acount = idx_to_account
            banks[graph_name] = df

    print("Loaded banks:", list(banks.keys()))

    # train on CPU by default; change device if you want GPU
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    agents, coord, history, evaluation_results = train_hierarchical(
        banks,
        episodes=500,
        steps_per_episode=50,
        batch_size=4000,
        threshold_values=np.linspace(0.01, 0.99, 20),
        suspicious_alpha=0.5,
        cost_per_intervention=0.01,
        beta_kl=0.05,
        eta_g=0.08,
        log_every=10,
        seed=42,
        device=device,
        margin_delta=0.1
    )

    print("Coordinator consensus:", coord.compute_consensus())
    print("Coordinator thresholds:", coord.thresholds)


if __name__ == "__main__":
    main()
