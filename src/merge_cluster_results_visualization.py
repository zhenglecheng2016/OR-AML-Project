

import pickle
import os
import pandas as pd
import re
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
import ast
import argparse
from pathlib import Path
from matplotlib.lines import Line2D


def merge_cluster(pkl_dir, patterns_path, output_dir):

    max_num_nodes = 5000

    def load_transaction_data(file_path, k=None):
        with open(file_path, 'r') as f:
            lines = f.readlines()

        attempts = {}
        cleaned_lines = []
        attempt_id = 0
        count = 0  # Track the number of valid lines read
        # Define the correct column names
        columns = [
            "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
            "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
            "Payment Format", "Is Laundering"
        ]
        inside_attempt = False  # Flag to track when inside a laundering attempt block

        for line in lines:
            line = line.strip()
            if not line:
                continue  # Skip empty lines

            # Detect start of laundering attempt
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                inside_attempt = True
                current_attempt = []  # Start new block
                continue

            # Detect end of laundering attempt
            if line.startswith("END LAUNDERING ATTEMPT"):
                if inside_attempt and current_attempt:
                    # Convert to DataFrame
                    df = pd.DataFrame([line.split(",") for line in current_attempt], columns=columns)
                    # Convert data types
                    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
                    df["From Bank"] = pd.to_numeric(df["From Bank"], errors='coerce')
                    df["To Bank"] = pd.to_numeric(df["To Bank"], errors='coerce')
                    df["Amount Received"] = pd.to_numeric(df["Amount Received"], errors='coerce')
                    df["Amount Paid"] = pd.to_numeric(df["Amount Paid"], errors='coerce')
                    df["Is Laundering"] = df["Is Laundering"].astype(int)
                    attempts[f"attempt_{attempt_id}"] = df
                    attempt_id += 1
                inside_attempt = False
                continue

            # Capture lines within a laundering attempt
            if inside_attempt:
                current_attempt.append(line)
                count += 1

                # Stop early if k limit is reached
                if k is not None and count >= k:
                    break

        return attempts


    graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']

    # === Step 1. Load all 7 pickle files ===
    file_paths = [pkl_dir / f'{name}.pkl' for name in graph_name]
    dicts = []

    for path in file_paths:
        with open(path, 'rb') as f:
            data = pickle.load(f)
            if isinstance(data, dict):
                dicts.append(data)
            else:
                raise ValueError(f"{path} does not contain a dictionary.")

    # === Step 2. Find the dictionary with the largest size ===
    largest_dict = max(dicts, key=lambda d: len(d))

    # === Step 3. Initialize a new merged dictionary ===
    merged_dict = {}

    # === Step 4. Iterate through clusters in the largest dictionary ===
    for key, cluster in largest_dict.items():
        merged_cluster = set(cluster)  # use set to avoid duplicates

        # Search for overlaps in other dictionaries
        for other_dict in dicts:
            if other_dict is largest_dict:
                continue
            for other_key, other_cluster in other_dict.items():
                # Check intersection
                if merged_cluster & set(other_cluster):
                    merged_cluster.update(other_cluster)

        cluster_added = False
        if len(merged_dict) > 0:
            for idx, item in merged_dict.items():
                ## merge two cluster if there is a overlap
                if len(merged_cluster.intersection(set(item)))>0:
                    merged_dict[idx] = list(merged_cluster.union(set(item)))
                    cluster_added = True
                    break
            if not cluster_added:
                merged_dict[key] = list(merged_cluster)
        else:
            merged_dict[key] = list(merged_cluster)



    attempts = load_transaction_data(patterns_path, k=3000)

    for key, accounts in merged_dict.items():
        for idx, patterns in attempts.items():
            count = 0
            for account in accounts:
                if sum(account == patterns['From Account']) > 0 or sum(account == patterns['To Account']) > 0:
                    count += 1
            if count > 1:
                print(f'Cluster results: {accounts}, matching accounts: {count}')
                print(f'Money-Laundering Patterns:')
                print(patterns[["Timestamp", "From Account", "To Account"]])
                print('\n')

    # === Step 5. (Optional) Save the merged dictionary ===
    with open(output_dir / 'merged_clusters.pkl', 'wb') as f:
        pickle.dump(merged_dict, f)
    print(f"Merged {len(largest_dict)} clusters into new dictionary with {len(merged_dict)} entries.")

#
# def draw_figure():
#     # ========= Step 1: Read and split text file =========
#     file_path = "./results/clustering/good_merge_clusters.txt"
#     with open(file_path, 'r') as f:
#         content = f.read()
#
#     # Split into cluster blocks
#     cluster_blocks = re.split(r'\n\s*\n', content.strip())
#     cluster_blocks = [b for b in cluster_blocks if b.strip()]
#
#     # ========= Step 2: Parse clusters and anomaly patterns =========
#     clusters = []
#     for block in cluster_blocks:
#         cluster_match = re.search(r"Cluster results:\s*(\[.*?\])", block)
#         if not cluster_match:
#             continue
#
#         cluster_accounts = set(eval(cluster_match.group(1)))
#         match_acc = re.search(r"matching accounts:\s*(\d+)", block)
#         matching_accounts = int(match_acc.group(1)) if match_acc else None
#
#         # Extract Money-Laundering Patterns table (ignore timestamp)
#         pattern_match = re.search(r"Money-Laundering Patterns:\n(.*)", block, re.DOTALL)
#         if pattern_match:
#             pattern_text = pattern_match.group(1).strip()
#             lines = [l.strip() for l in pattern_text.split("\n") if l.strip()]
#             df_lines = [l for l in lines if re.match(r"^\d+", l)]
#             if df_lines:
#                 # Extract only From and To (ignore timestamp)
#                 df = pd.DataFrame([re.split(r"\s+", l, maxsplit=4)[3:] for l in df_lines],
#                                   columns=["From", "To"])
#             else:
#                 df = pd.DataFrame(columns=["From", "To"])
#         else:
#             df = pd.DataFrame(columns=["From", "To"])
#
#         clusters.append({
#             "cluster_accounts": cluster_accounts,
#             "matching_accounts": matching_accounts,
#             "patterns": df
#         })
#
#     # ========= Step 3: Visualize each cluster =========
#     for i, c in enumerate(clusters, 1):
#         cluster_accounts = c["cluster_accounts"]
#         patterns = c["patterns"]
#
#         if patterns.empty:
#             continue
#
#         # Build graph
#         G = nx.DiGraph()
#
#         # Add unique nodes for all accounts in this cluster
#         all_accounts_in_patterns = set(patterns["From"]) | set(patterns["To"])
#         for acc in cluster_accounts | all_accounts_in_patterns:
#             G.add_node(acc)
#
#         # Add edges from anomaly patterns
#         for _, row in patterns.iterrows():
#             G.add_edge(row["From"], row["To"])
#
#         # Categorize accounts
#         identified_anomalies = cluster_accounts & all_accounts_in_patterns
#         missed_anomalies = all_accounts_in_patterns - cluster_accounts
#         normal_accounts = cluster_accounts - all_accounts_in_patterns
#
#         # Connect normal accounts to a reference node
#         if normal_accounts:
#             reference = next(iter(cluster_accounts))
#             for acc in normal_accounts:
#                 if acc != reference:
#                     G.add_edge(acc, reference)
#
#         # Assign colors
#         colors = []
#         for node in G.nodes():
#             if node in identified_anomalies:
#                 colors.append("red")  # anomaly found by clustering
#             elif node in missed_anomalies:
#                 colors.append("orange")  # anomaly missed by clustering
#             elif node in normal_accounts:
#                 colors.append("skyblue")  # normal account in cluster
#             else:
#                 colors.append("gray")  # background/unrelated
#
#         # Draw graph
#         plt.figure(figsize=(8, 6))
#         pos = nx.spring_layout(G, seed=42)
#         nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=500)
#         nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", arrowsize=10)
#         nx.draw_networkx_labels(G, pos, font_size=8)
#
#         plt.title(f"Cluster {i}: {len(cluster_accounts)} accounts, {len(all_accounts_in_patterns)} anomaly accounts")
#         legend_elements = [
#             plt.Line2D([0], [0], marker='o', color='w', label='Identified anomaly', markerfacecolor='red',
#                        markersize=8),
#             plt.Line2D([0], [0], marker='o', color='w', label='Missed anomaly', markerfacecolor='orange', markersize=8),
#             plt.Line2D([0], [0], marker='o', color='w', label='Normal account', markerfacecolor='skyblue', markersize=8)
#         ]
#         plt.legend(handles=legend_elements, loc='best')
#         plt.axis("off")
#         plt.tight_layout()
#         plt.show()


def draw_figure(visualization_text, output_dir):
    # ========= Step 1: Read and split text file =========
    file_path = visualization_text
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split into cluster blocks
    cluster_blocks = re.split(r"\n\s*\n", content.strip())
    cluster_blocks = [b for b in cluster_blocks if b.strip()]

    # ========= Step 2: Parse clusters and anomaly patterns =========
    clusters = []
    for block in cluster_blocks:
        cluster_match = re.search(r"Cluster results:\s*(\[.*?\])", block)
        if not cluster_match:
            continue

        # safer than eval(...)
        cluster_accounts = set(ast.literal_eval(cluster_match.group(1)))

        match_acc = re.search(r"matching accounts:\s*(\d+)", block)
        matching_accounts = int(match_acc.group(1)) if match_acc else None

        # Extract Money-Laundering Patterns table
        pattern_match = re.search(r"Money-Laundering Patterns:\n(.*)", block, re.DOTALL)
        rows = []

        if pattern_match:
            pattern_text = pattern_match.group(1).strip()
            lines = [l.rstrip() for l in pattern_text.split("\n") if l.strip()]

            # Keep only data rows that start with a row index
            df_lines = [l for l in lines if re.match(r"^\s*\d+\s+", l)]

            for l in df_lines:
                # Replace tabs with spaces, then split into:
                # index, date, time, from_account, to_account, from_country, to_country
                clean_line = re.sub(r"\t+", " ", l.strip())
                parts = re.split(r"\s+", clean_line, maxsplit=6)

                if len(parts) >= 7:
                    rows.append({
                        "From": parts[3],
                        "To": parts[4],
                        "FromCountry": parts[5],
                        "ToCountry": parts[6],
                    })

        if rows:
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(columns=["From", "To", "FromCountry", "ToCountry"])

        clusters.append({
            "cluster_accounts": cluster_accounts,
            "matching_accounts": matching_accounts,
            "patterns": df
        })

    # ========= Step 3: Visualize each cluster =========
    for i, c in enumerate(clusters, 1):
        cluster_accounts = c["cluster_accounts"]
        patterns = c["patterns"]

        if patterns.empty:
            continue

        # Build MultiDiGraph
        G = nx.MultiDiGraph()

        # Collect accounts appearing in patterns
        all_accounts_in_patterns = set(patterns["From"]) | set(patterns["To"])
        all_accounts = list(cluster_accounts | all_accounts_in_patterns)

        # Map accounts to short labels A, B, C, ...
        account_map = {acc: chr(65 + idx) for idx, acc in enumerate(all_accounts)}

        # Build account -> country map from pattern table
        account_country = {}
        for _, row in patterns.iterrows():
            if row["From"] not in account_country:
                account_country[row["From"]] = row["FromCountry"]
            if row["To"] not in account_country:
                account_country[row["To"]] = row["ToCountry"]

        # For accounts not appearing in pattern table
        for acc in all_accounts:
            account_country.setdefault(acc, "Unknown")

        # Add nodes
        for acc in all_accounts:
            G.add_node(account_map[acc])

        # Add edges
        for _, row in patterns.iterrows():
            G.add_edge(account_map[row["From"]], account_map[row["To"]])

        # Optional: connect cluster-only accounts to a reference node
        normal_accounts = cluster_accounts - all_accounts_in_patterns
        if normal_accounts and cluster_accounts:
            reference = next(iter(cluster_accounts))
            for acc in normal_accounts:
                if acc != reference:
                    G.add_edge(account_map[acc], account_map[reference])

        # ========= Step 4: Assign colors by country =========
        countries = sorted(set(account_country.values()))
        cmap = plt.get_cmap("tab20")
        country_color_map = {
            country: cmap(idx % 20) for idx, country in enumerate(countries)
        }

        node_colors = []
        for node in G.nodes():
            original_acc = next(acc for acc, short in account_map.items() if short == node)
            country = account_country.get(original_acc, "Unknown")
            node_colors.append(country_color_map[country])

        # ========= Step 5: Draw =========
        plt.figure(figsize=(10, 6))
        pos = nx.circular_layout(G)

        nx.draw_networkx_nodes(
            G,
            pos,
            node_color=node_colors,
            node_size=3000,
            edgecolors="black",
            linewidths=2.2
        )

        nx.draw_networkx_edges(
            G,
            pos,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=60,
            connectionstyle="arc3,rad=0.1"
        )

        nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")

        # Optional title
        # plt.title(f"Money Laundering Patterns with Loop Structure", fontsize=14)

        # ========= Step 6: Legend for nationality =========
        legend_elements = [
            Line2D(
                [0], [0],
                marker="o",
                color="w",
                label=country,
                markerfacecolor=country_color_map[country],
                markeredgecolor="black",
                markersize=10
            )
            for country in countries
        ]

        plt.legend(
            handles=legend_elements,
            title="Bank ID",
            fontsize=18,
            loc='center',
            frameon=True
        )

        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            output_dir / f"cluster_{i}_visualization.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge country clusters and render selected case diagrams")
    parser.add_argument('--pkl-dir', type=Path, help='directory containing the seven market cluster pickle files')
    parser.add_argument('--patterns', type=Path, default=Path('./data/HI-Small_patterns.txt.txt'))
    parser.add_argument('--visualization-text', type=Path, help='annotated merged-cluster text consumed by the drawing step')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=['merge', 'draw', 'both'], default='both')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ('merge', 'both'):
        if args.pkl_dir is None:
            parser.error('--pkl-dir is required for merge')
        merge_cluster(args.pkl_dir, args.patterns, args.output_dir)
    if args.mode in ('draw', 'both'):
        if args.visualization_text is None:
            parser.error('--visualization-text is required for drawing')
        draw_figure(args.visualization_text, args.output_dir)
