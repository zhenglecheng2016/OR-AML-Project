
import pandas as pd
from pathlib import Path
import re
# import pickle
import numpy as np
import pickle as pkl
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import torch

DATA_ROOT = Path(__file__).resolve().parents[1]


## We merge the bank by countries.
def merge_banks():
    # Step 1: Load data into DataFrame
    df = pd.read_csv(DATA_ROOT / 'HI-Small_accounts.csv')

    # Step 2: Extract base bank name (remove "#number")
    df["Base Bank Name"] = df["Bank Name"].apply(lambda x: re.sub(r"\s*#\d+", "", x).strip())

    # Step 3: Extract the number after "#" in Entity Name
    df["Entity Number"] = df["Entity Name"].apply(lambda x: int(re.findall(r"#(\d+)", x)[0]) if re.findall(r"#(\d+)", x) else None)

    us_banks = ["National Bank of Harrisburg", "Savings Bank of Omaha", "National Bank of Cleveland",
     "Bank of New York", "National Bank of Detroit", "National Bank of Boston", "National Bank of Helena",
     "National Bank of Laramie", "Savings Bank of Topeka", "First Bank of Springfield", "Bank of Harrisburg",
     "Savings Bank of Dallas", "Bank of Arkadelphia", "Savings Bank of Huron", "Savings Bank of Providence",
     "Bank of Denver", "Bank of Dallas", "First Bank of Tuscon", "Bank of Fairfield", "Savings Bank of Fort Wayne",
     "Bank of Billings", "First Bank of Seattle", "First Bank of Tampa", "Bank of Watertown", "First Bank of Dallas",
     "Bank of New Orleans", "National Bank of the Valley", "Bank of Chicago", "Bank of Albany", "First Bank of New Orleans",
     "Bank of Providence", "First Bank of Houston", "Bank of Pittsburgh", "First Bank of Los Angeles", "Bank of Helena",
     "Savings Bank of Los Angeles", "Bank of Boston", "Bank of Portland", "Savings Bank of Harrisburg", "First Bank of Detroit",
     "Bank of Detroit", "First Bank of Omaha", "Bank of Huron", "Bank of Augusta", "First Bank of Augusta",
     "Savings Bank of Phoenix", "National Bank of New Orleans", "Savings Bank of Madison", "Savings Bank of Albany",
     "National Bank of Lincoln", "City National Bank", "First Bank of Chicago", "National Bank of Watertown",
     "First Bank of Boston", "First Bank of Helena", "Bank of Tuscon", "National Bank of Albany",
     "Bank of Springfield", "Savings Bank of New Orleans", "First Bank of Miami", "National Bank of Chicago",
     "Bank of Madison", "National Bank of Huron", "National Bank of Los Angeles", "National Bank of the South",
     "National Bank of Fort Wayne", "First Bank of Lincoln", "National Bank of Miami", "Bank of Phoenix",
     "Bank of Cleveland", "National Bank of Dallas", "National Bank of Omaha", "National Bank of Indianapolis",
     "First Bank of Watertown", "Bank of Tampa", "First Bank of Montpelier", "First Bank of Albany", "Bank of Columbus",
     "First Bank of Hartford", "Bank of Butte", "Savings Bank of Pittsburgh", "Savings Bank of Denver", "Bank of Fort Wayne",
     "First Bank of Phoenix", "National Bank of Seattle", "First Bank of Providence", "National Bank of Phoenix",
     "Savings Bank of Lincoln", "First Bank of the West", "Savings Bank of Springfield", "Bank of Seattle",
     "First Bank of Fort Wayne", "Savings Bank of Houston", "First Bank of Butte", "Savings Bank of New York",
     "Savings Bank of Detroit", "Bank of the West", "Bank of Sacramento", "Plateau Savings Bank", "Bank of Laramie",
     "Oasis Community Bank", "First Bank of Cleveland", "National Bank of Portsmouth", "Oak Federal Bank", "Bank of Dallas",
     "Bank of Montpelier", "National Bank of Lacrosse", "Desert Savings Bank", "Savings Bank of Sacramento",
     "National Bank of Topeka", "National Bank of Philadelphia", "Savings Bank of Columbus", "National Bank of New York",
     "Bank of Topeka", "Bank of Miami", "First Bank of Harrisburg", "Bank of Indianapolis", "National Bank of Sacramento",
     "Bank of Bridgeport", "First Bank of New York", "Bank of Philadelphia", "Bank of Los Angeles", "Bank of Omaha",
     "Bank of Lincoln", "Bank of the Valley", "Savings Bank of Portsmouth", "Bank of Chicago", "Savings Bank of Cleveland",
     "Bank of Milford", "Mountain Federal Bank", "Bank of Houston", "National Bank of Plattsburg", "Savings Bank of Helena",
     "Bank of Omaha", "Bank of Denver", "Bank of Philadelphia", "Bank of Seattle", "Bank of Newbury", "Bank of Fort Wayne",
     "Bank of Boston", "Bank of Portland", "Bank of Madison", "Bank of Tampa", "Bank of Phoenix", "Bank of Cleveland",
     "Bank of Detroit", "Bank of Huron", "Bank of Augusta", "Bank of Chicago", "Bank of Albany", "Bank of Harrisburg",
     "National Bank of Springfield", "National Bank of Tampa"]

    # Step 4: Merge duplicates and concatenate values
    bank_dict = {}
    for _, row in df.iterrows():
        base_name = row["Base Bank Name"]
        if base_name in us_banks:
            # row["Base Bank Name"] = 'US Bank'
            base_name = 'US Bank'
        # if base_name == 'US Bank':
        #     values = [row["Bank ID"]]  # your chosen values
        # else:
        values = [row["Entity Number"], row["Bank ID"]]  # your chosen values

        if base_name in bank_dict:
            # Extend only with new numbers (avoid duplicates)
            for v in values:
                if v not in bank_dict[base_name]:
                    bank_dict[base_name].append(v)
        else:
            bank_dict[base_name] = values.copy()

    # Step 5: Display result
    # for key, vals in bank_dict.items():
    #     print(f"{key}: {vals}")
    # Sort the dictionary by the size (length) of each value list, descending
    sorted_banks = sorted(bank_dict.items(), key=lambda x: len(x[1]), reverse=True)

    for key, vals in sorted_banks:
        # print(f"{key}: {vals} (size = {len(vals)})")
        print(f"{key}: {vals})")

    # Save the sorted dictionary into a pickle file
    with open(DATA_ROOT / "sorted_bank_dict.pkl", "wb") as f:
        pkl.dump(sorted_banks, f)


def minmax_normalize(x, axis=0, eps=1e-8):
    """
    Column-wise min-max normalization for numpy arrays.
    Keeps shape and returns float32.
    """
    x = np.asarray(x, dtype=np.float32)
    mn = x.min(axis=axis, keepdims=True)
    mx = x.max(axis=axis, keepdims=True)
    return (x - mn) / (mx - mn + eps)

def minmax_normalize_with_min_max(x, mn, mx, eps=1e-8):
    """
    Column-wise min-max normalization for numpy arrays.
    Keeps shape and returns float32.
    """
    x = np.asarray(x, dtype=np.float32)
    # mn = x.min(axis=axis, keepdims=True)
    # mx = x.max(axis=axis, keepdims=True)
    return (x - mn) / (mx - mn + eps)


def train_test_split_chronologically(df, all_labels, train_ratio=0.6, random_state=42):
    # Example: assume your dataframe is called df and has a 'timestamp' column
    # Ensure the timestamp column is in datetime format
    df['Timestamp'] = pd.to_datetime(df['Timestamp'] * 10 ** 9)

    # Sort the dataset by timestamp
    df = df.sort_values(by='Timestamp')
    df = df.reset_index(drop=True)
    # Compute split index
    split_index = int(len(df) * train_ratio)
    print('The time at the splitting point: ', df.iloc[split_index]['Timestamp'])
    # Split chronologically
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]
    label = all_labels[train_df.index]
    train_idx, test_idx = train_test_split(
        np.arange(len(train_df)),
        test_size=0.5,
        random_state=random_state,
        stratify=label if len(np.unique(label)) > 1 else None,  # avoid errors
    )
    test_idx = np.array(list(set(test_df.index) - set(train_idx)))
    print(f"Training set: {len(train_df)} samples")
    print(f"Test set: {len(test_df)} samples")

    return train_idx, test_idx, df


def build_graph(transactions: pd.DataFrame, account_membership: dict,
                min_v: np.array, max_v: np.array,
                test_size: float = 0.80, random_state: int = 42):
    """
    Build a directed account graph for edge classification.

    Returns a dict with:
    - edges: [num_edges, 2]
    - edge_attrs: [num_edges, num_features]
    - edge_labels: [num_edges]
    - account_membership: [num_nodes, 2]
    - train_idx, test_idx
    - account_to_idx, idx_to_account
    - edge_txn_idx: original row indices
    - feat: node features (aggregated edge attributes + degree)
    """
    # --- Pre-select edge attribute columns ---
    attr_cols = [
        "Amount Paid",
        "Payment Format_ACH",
        "Payment Format_Bitcoin",
        "Payment Format_Cash",
        "Payment Format_Cheque",
        "Payment Format_Credit Card",
        "Payment Format_Reinvestment",
        "Payment Format_Wire",
    ]

    # --- Deduplicate edges (keep first occurrence) ---
    transactions = transactions.drop_duplicates(
        subset=["From Account", "To Account"], keep="first"
    ).reset_index(drop=False)  # preserve original index as 'index'
    transactions.rename(columns={"index": "raw_txn_idx"}, inplace=True)

    # --- Map accounts to contiguous indices ---
    unique_accounts = pd.unique(pd.concat([transactions["From Account"], transactions["To Account"]]))
    # Sort if you need deterministic ordering
    unique_accounts = np.sort(unique_accounts)
    account_to_idx = {acc: i for i, acc in enumerate(unique_accounts)}
    idx_to_account = {i: acc for i, acc in enumerate(unique_accounts)}

    n_nodes = len(unique_accounts)
    # --- Build edge arrays vectorized ---
    u = transactions["From Account"].map(account_to_idx).to_numpy()
    v = transactions["To Account"].map(account_to_idx).to_numpy()
    all_edges = np.column_stack((u, v)).astype(np.int64)

    # Edge attributes
    all_attrs = transactions[attr_cols].to_numpy(dtype=np.float32)
    all_attrs = minmax_normalize_with_min_max(all_attrs, min_v, max_v)

    # Edge labels and original transaction indices
    all_labels = transactions["Is Laundering"].to_numpy(dtype=np.int64)
    all_txn_idx = transactions["raw_txn_idx"].to_numpy(dtype=np.int64)

    # --- Train/test split ---
    train_idx, test_idx = train_test_split(
        np.arange(len(all_labels)),
        test_size=test_size,
        random_state=random_state,
        stratify=all_labels if len(np.unique(all_labels)) > 1 else None
    )

    # --- Account membership vector ---
    account_mem = np.array([account_membership[acc] for acc in unique_accounts])

    # # --- Build PyG-style edge_index (undirected) ---
    # edge_index_all = torch.tensor(all_edges.T, dtype=torch.long)
    # edge_index_all = to_undirected(edge_index_all, num_nodes=n_nodes)
    #
    # # Duplicate edge attributes for undirected edges
    # edge_attr_all = torch.tensor(all_attrs, dtype=torch.float)
    # edge_attr_all = torch.cat([edge_attr_all, edge_attr_all], dim=0)
    #
    # # --- Node feature aggregation (incident edge mean) ---
    # F_e = edge_attr_all.shape[1]
    # x = torch.zeros((n_nodes, F_e), dtype=torch.float)
    # counts = torch.zeros(n_nodes, dtype=torch.float)
    #
    # src = edge_index_all[0]
    # print('shape of x is ', x.shape)
    # x.index_add_(0, src, edge_attr_all)
    # counts.index_add_(0, src, torch.ones_like(src, dtype=torch.float))
    # counts = counts.clamp(min=1).unsqueeze(1)
    # feature = x / counts

    F_e = all_attrs.shape[1]
    x = torch.zeros((n_nodes, F_e), dtype=torch.float)
    counts = torch.zeros(n_nodes, dtype=torch.float)

    src = torch.tensor(all_edges[:, 0], dtype=torch.long)  # ONLY original directed edges
    edge_attr_tensor = torch.tensor(all_attrs, dtype=torch.float)

    x.index_add_(0, src, edge_attr_tensor)
    counts.index_add_(0, src, torch.ones(src.size(0), dtype=torch.float))
    counts = counts.clamp(min=1).unsqueeze(1)
    feature = x / counts

    # --- Add normalized degree as node feature ---
    degrees = np.bincount(all_edges.flatten(), minlength=n_nodes).reshape(-1, 1)
    degrees = torch.tensor(minmax_normalize(degrees, axis=0), dtype=torch.float)
    feature = torch.cat([feature, degrees], dim=1)

    return {
        "edges": all_edges,
        "edge_attrs": all_attrs,
        "edge_labels": all_labels,
        "account_membership": account_mem,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "account_to_idx": account_to_idx,
        "idx_to_account": idx_to_account,
        "edge_txn_idx": all_txn_idx,
        "feat": feature,
    }


# def build_graph(transactions: pd.DataFrame, account_membership: dict, min_v: np.array, max_v: np.array, test_size: float = 0.80,
#                 random_state: int = 42):
#     """
#     Build a directed account graph for edge classification.
#     - edge_labels come from transactions['Is Laundering'] (0/1 per edge).
#     - No node labels are produced.
#     - Optionally sample non-edges as extra negatives if include_non_edges=True.
#     """
#     # --- Map accounts to contiguous indices ---
#
#     # adjacency_matrix = np.zeros((n, n), dtype=np.int64)
#     # print('Shape of adjacency matrix:', adjacency_matrix.shape)
#     # --- Collect real (existing) edges + attributes + labels ---
#
#
#     # Pre-pick attribute columns you want as edge features
#     attr_cols = [
#         "Amount Paid",
#         "Payment Format_ACH",
#         "Payment Format_Bitcoin",
#         "Payment Format_Cash",
#         "Payment Format_Cheque",
#         "Payment Format_Credit Card",
#         "Payment Format_Reinvestment",
#         "Payment Format_Wire",
#     ]
#
#     # unique_accounts = set(transactions["From Account"]).union(set(transactions["To Account"]))
#     # accounts = sorted(unique_accounts)
#     # account_to_idx = {acc: i for i, acc in enumerate(accounts)}
#     # edges = []
#     # edge_idx = []
#     # for i in range(len(transactions)):
#     #     row = transactions.iloc[i]
#     #     f_acc, t_acc = row["From Account"], row["To Account"]
#     #     u, v = account_to_idx[f_acc], account_to_idx[t_acc]
#     #     ## check the duplication
#     #     if (u, v) not in edges:
#     #         # Edge list + edge attributes + edge label
#     #         edges.append((u, v))
#     #         edge_idx.append(i)
#
#     unique_accounts = pd.Index(
#         transactions["From Account"]
#     ).union(transactions["To Account"])
#
#     account_to_idx = {acc: i for i, acc in enumerate(unique_accounts)}
#     u = transactions["From Account"].map(account_to_idx).to_numpy()
#     v = transactions["To Account"].map(account_to_idx).to_numpy()
#
#     edges_array = np.column_stack((u, v))
#
#     # Get unique edges and first indices
#     _, unique_idx = np.unique(edges_array, axis=0, return_index=True)
#
#     edges = [tuple(edges_array[i]) for i in unique_idx]
#     edge_idx = unique_idx.tolist()
#
#
#
#     # filter out the duplicate edges
#     transactions = transactions.iloc[edge_idx]
#
#     # filter out the duplicate edges
#     transactions = transactions.drop_duplicates(subset=["From Account", "To Account"], keep="first").reset_index(drop=True)
#
#     edge_labels = np.asarray(transactions["Is Laundering"], dtype=np.int64)
#
#     train_idx, test_idx = train_test_split(
#         np.arange(len(transactions)),
#         test_size=test_size,
#         random_state=random_state,
#         stratify=edge_labels if len(np.unique(edge_labels)) > 1 else None,  # avoid errors
#     )
#
#     # train_idx, test_idx, transactions = train_test_split_chronologically(transactions, edge_labels, train_ratio=train_size, random_state=random_state)
#     unique_accounts = set(transactions["From Account"]).union(set(transactions["To Account"]))
#     accounts = sorted(unique_accounts)
#     n = len(accounts)
#     account_to_idx = {acc: i for i, acc in enumerate(accounts)}
#     idx_to_account = {i: acc for acc, i in account_to_idx.items()}
#     edges = []
#     edge_attrs = []
#     edge_labels = []
#     edge_txn_idx = []  # NEW: track which row in raw df produced this edge
#     edge_idx = []
#     for i in range(len(transactions)):
#         row = transactions.iloc[i]
#         f_acc, t_acc = row["From Account"], row["To Account"]
#         u, v = account_to_idx[f_acc], account_to_idx[t_acc]
#         ## check the duplication
#         # if (u, v) not in edges:
#         # Edge list + edge attributes + edge label
#         edges.append((u, v))
#         edge_attrs.append([row[c] for c in attr_cols])
#         edge_labels.append(int(row["Is Laundering"]))  # 0/1 per transaction (edge)
#         edge_txn_idx.append(row.name)  # keep raw index
#         edge_idx.append(i)
#
#     all_edges = np.asarray(edges, dtype=np.int64)
#     all_attrs = np.asarray(edge_attrs, dtype=np.float32)
#     all_txn_idx = np.asarray(edge_txn_idx, dtype=np.int64)
#     all_labels = np.asarray(edge_labels, dtype=np.int64)
#
#     account_mem = np.array(list(map(lambda x: account_membership[x], account_to_idx.keys())))
#     all_attrs = minmax_normalize_with_min_max(all_attrs, min_v, max_v)
#
#     n_nodes = n
#     # ---- Message passing graph: use ALL edges to construct edge_index ----
#     edge_index_all = torch.tensor(all_edges.T, dtype=torch.long)  # (2, E_all)
#     edge_index_all = to_undirected(edge_index_all, num_nodes=n_nodes)
#     # Duplicate edge attributes for undirected edge_index
#     edge_attr_all = torch.tensor(all_attrs, dtype=torch.float)
#     edge_attr_all = torch.cat([edge_attr_all, edge_attr_all], dim=0)  # (2*E_all, F)
#
#     # ---- Build node features by aggregating all incident edge attributes (mean) ----
#     F_e = edge_attr_all.shape[1]
#     x = torch.zeros((n_nodes, F_e), dtype=torch.float)
#     counts = torch.zeros(n_nodes, dtype=torch.float)
#     srcs = edge_index_all[0].cpu().numpy()
#     eattrs = edge_attr_all.cpu().numpy()
#     for i in range(edge_index_all.shape[1]):
#         u = int(srcs[i])
#         x[u] += torch.tensor(eattrs[i], dtype=torch.float)
#         counts[u] += 1
#     counts = counts.unsqueeze(1)
#     counts[counts == 0] = 1.0
#     feature = x / counts
#
#     # all_edges = edges
#     # all_attrs = edge_attrs
#     # all_labels = edge_labels
#     # all_txn_idx = edge_txn_idx
#     # num_nodes = all_edges.max() + 1  # assuming node indices start from 0
#     degrees = np.bincount(all_edges.flatten(), minlength=n_nodes).reshape(-1, 1)
#     degrees = torch.tensor(minmax_normalize(degrees, axis=0))
#     print('shape of degree matrix:', degrees.shape)
#     print('shape of feature matrix:', feature.shape)
#     feature = torch.cat((feature, degrees), dim=1)
#     print('after concaternation, shape of feature matrix:', feature.shape)
#     return {
#         # "adjacency": adjacency_matrix,
#         "edges": all_edges,  # [num_edges, 2] (u,v)
#         "edge_attrs": all_attrs,  # [num_edges, num_features]
#         "edge_labels": all_labels,  # [num_edges] from "Is Laundering"
#         "account_membership": account_mem,  # [num_edges, 2] (group_u, group_v)
#         "train_idx": train_idx,
#         "test_idx": test_idx,
#         "account_to_idx": account_to_idx,
#         "idx_to_account": idx_to_account,
#         "edge_txn_idx": all_txn_idx,  # NEW FIELD
#         "feat": feature,
#     }


def partition_graphs():
    with open(DATA_ROOT / "sorted_bank_dict.pkl", "rb") as f:
        loaded_banks = pkl.load(f)
    ## load top 6 banks
    # ===== Load data =====
    # df = pd.read_csv("./dataset/HI-Small_Trans.csv")
    # df = pd.read_csv("../dataset/new_transactions.csv")
    # df = pd.read_csv("../data generation/filtered_transactions_1.csv")
    df = pd.read_csv(DATA_ROOT / "new_transactions.csv")
    min, max = df["Amount Paid"].min(), df["Amount Paid"].max()
    mean, var = df["Amount Paid"].mean(), df["Amount Paid"].std()
    print(f'Overall: min = {min}, max = {max}, mean = {mean}, var = {var}')
    k = 6
    df_list = []
    transaction_idx_from = []
    transaction_idx_to = []
    bank_membership_from = {}
    bank_membership_to = {}
    for i in range(k):
        bank_id_set = set(loaded_banks[i][1])
        bank_membership_from[i] = df.index[df["From Bank"].isin(bank_id_set)].tolist()
        bank_membership_to[i] = df.index[df["To Bank"].isin(bank_id_set)].tolist()
        transaction_idx = list(set(bank_membership_from[i]).union(bank_membership_to[i]))
        df_list.append(df.iloc[transaction_idx])
        print(f"Total banks = {len(bank_id_set)} in country {loaded_banks[i][0]}")
        print('Without duplicating transactions for cross-graph nodes:')
        print(f"Transactions in {i}-th group = {len(df_list[i])}")
    for i in range(k):
        transaction_idx_from.extend(bank_membership_from[i])
        transaction_idx_to.extend(bank_membership_to[i])
    i += 1
    bank_membership_from[i] = set(range(len(df))) - set(transaction_idx_from)
    bank_membership_to[i] = set(range(len(df))) - set(transaction_idx_to)
    remaining_transaction_id = list(bank_membership_from[i].union(bank_membership_to[i]))
    df_list.append(df.iloc[remaining_transaction_id])
    bank_id_set = set(loaded_banks[i][1])
    print(f"Total banks = {len(bank_id_set)} in country {loaded_banks[i][0]}")
    print('Without duplicating transactions for cross-graph nodes:')
    print(f"Transactions in {i}-th group = {len(df_list[i])}")

    # ===== Step 3: Assign accounts to graph membership =====
    account_membership = {}  # account_id -> 0 (large) or 1 (small)
    for i in range(k+1):
        for idx in bank_membership_from[i]:
            from_acc = df["From Account"][idx]
            account_membership[from_acc] = i
        for idx in bank_membership_to[i]:
            to_acc = df["To Account"][idx]
            account_membership[to_acc] = i

    attr_cols = [
        "Amount Paid",
        "Payment Format_ACH",
        "Payment Format_Bitcoin",
        "Payment Format_Cash",
        "Payment Format_Cheque",
        "Payment Format_Credit Card",
        "Payment Format_Reinvestment",
        "Payment Format_Wire",
    ]
    for i in range(k+1):
        df_list[i] = pd.DataFrame(df_list[i])
        if i == 0 :
            min_v = df_list[0][attr_cols].min(axis=0).values.reshape(1, -1)
            max_v = df_list[0][attr_cols].max(axis=0).values.reshape(1, -1)
        print('After duplicating transactions for cross-graph nodes:')
        print(f"Transactions in {i}-th group = {len(df_list[i])}")

    output = DATA_ROOT / 'rebuilt_benchmark_20_80'
    output.mkdir(parents=True, exist_ok=True)
    for i in range(k + 1):
        print(f'Processing graphs for {i}-th graph')
        bank_name = 'Rest_countries' if i == k else loaded_banks[i][0]
        if bank_name == 'US Bank':
            bank_name = 'US bank'
        graph_list = build_graph(df_list[i], account_membership, min_v, max_v)
        np.savez_compressed(output / f'{bank_name}_graph.npz', **graph_list)


if __name__ == "__main__":
    # merge_banks()
    partition_graphs()
