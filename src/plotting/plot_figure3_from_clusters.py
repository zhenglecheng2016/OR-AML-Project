"""Draw Figure 3 bar charts from trusted per-country cluster pickle files.

Default: plot the supplied, method-unidentified clustering set. For comparison,
repeat --method 'METHOD=FOLDER' once for each method. Each folder must contain
all seven country pickle files. Only load pickle files from a trusted source.

Labels: an account is pattern-positive if it is an endpoint of a transaction
with Is Laundering=1 in the complete patterns file. Unmatched accounts are not
proven benign. Cluster counts must include ALL clusters, including no-hit ones.
By default accounts are counted once within each cluster, and may occur in
multiple clusters (matching the original 'in all clusters' metric). Use
--account-counting unique to count each account once per country instead.
Overall sums country counts; it is not a global account deduplication.
"""
from pathlib import Path
import argparse
import csv
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COUNTRIES = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank',
             'Spain Bank', 'China Bank', 'Rest_countries']
DISPLAY = ['US Bank', 'Germany Bank', 'France Bank', 'Italy Bank',
           'Spain Bank', 'China Bank', 'Rest Countries', 'Overall']
METRICS = {
    'N_clusters': ('Cluster.png', 'Number of Clusters'),
    'N_malicious': ('Anomalies.png', 'Total Number of Malicious Accounts in All Clusters'),
    'N_accounts': ('Account.png', 'Number of Accounts'),
    'Mal_ratio': ('Anomaly_Ratio.png', 'Ratio of Malicious Accounts'),
    'N_empty': ('NoAnomalyCluster.png', 'Number of Clusters Without Any Malicious Accounts'),
}


def load_pattern_labels(path):
    positive = set()
    banks_by_account = {}
    inside = False
    n_transactions = 0
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith('BEGIN LAUNDERING ATTEMPT'):
                if inside:
                    raise ValueError(f'Nested pattern block at line {line_number}')
                inside = True
            elif line.startswith('END LAUNDERING ATTEMPT'):
                if not inside:
                    raise ValueError(f'Unexpected block ending at line {line_number}')
                inside = False
            elif inside:
                row = next(csv.reader([line]))
                if len(row) != 11:
                    raise ValueError(f'Expected 11 fields at pattern line {line_number}')
                row = [v.strip() for v in row]
                label = int(row[10])
                if label not in (0, 1):
                    raise ValueError(f'Invalid laundering label at line {line_number}')
                for bank, account in [(row[1], row[2]), (row[3], row[4])]:
                    banks_by_account.setdefault(account, set()).add(str(int(bank)))
                    if label == 1:
                        positive.add(account)
                n_transactions += 1
    if inside:
        raise ValueError('Patterns file ends inside an incomplete attempt')
    if not positive:
        raise ValueError('No positive account labels found in patterns file')
    ambiguous = [a for a, banks in banks_by_account.items() if len(banks) > 1]
    if ambiguous:
        raise ValueError('Account IDs occur at multiple banks in patterns file; '
                         'the account-only PKLs cannot resolve these identities: '
                         + repr(ambiguous[:5]))
    return positive, n_transactions


def load_clusters(path):
    with Path(path).open('rb') as stream:
        data = pickle.load(stream)  # Trusted local files only.
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected cluster-ID -> account-list dictionary')
    clusters = {}
    for key, accounts in data.items():
        if not isinstance(accounts, (list, tuple, set)):
            raise ValueError(f'{path}: cluster {key!r} is not an account sequence')
        if any(not isinstance(a, str) or not a.strip() for a in accounts):
            raise ValueError(f'{path}: account identifiers must be nonempty strings')
        cluster = {a.strip() for a in accounts}
        if not cluster:
            raise ValueError(f'{path}: empty cluster {key!r}')
        clusters[key] = cluster
    return clusters


def summarize(clusters, positives, counting):
    union = set().union(*clusters.values()) if clusters else set()
    accounts = len(union) if counting == 'unique' else sum(map(len, clusters.values()))
    malicious = (len(union & positives) if counting == 'unique'
                 else sum(len(c & positives) for c in clusters.values()))
    return dict(N_clusters=len(clusters), N_accounts=accounts, N_malicious=malicious,
                N_empty=sum(not (c & positives) for c in clusters.values()),
                Mal_ratio=malicious / accounts if accounts else 0.0)


def main(args):
    specifications = args.method or [
        'Saved clustering=' + str(Path('./results/best_clustering'))]
    methods = {}
    for spec in specifications:
        label, sep, folder = spec.partition('=')
        if not sep or not label.strip() or not folder.strip():
            raise ValueError('--method must be LABEL=FOLDER')
        if label in methods:
            raise ValueError(f'Duplicate method label: {label}')
        methods[label] = Path(folder)
    if len(methods) != 4:
        warnings.warn(f'{len(methods)} clustering set(s) supplied; this is not the '
                      'complete four-method Figure 3 comparison.')
    positives, transactions = load_pattern_labels(args.patterns)
    rows, audit = [], []
    for method, folder in methods.items():
        for country in COUNTRIES:
            clusters = load_clusters(folder / f'{country}.pkl')
            rows.append(dict(Method=method, Market=country,
                             **summarize(clusters, positives, args.account_counting)))
            for cluster_id, accounts in clusters.items():
                audit.append(dict(Method=method, Market=country, Cluster=str(cluster_id),
                                  N_accounts=len(accounts),
                                  N_pattern_positive=len(accounts & positives)))
    df = pd.DataFrame(rows)
    count_columns = ['N_clusters', 'N_accounts', 'N_malicious', 'N_empty']
    totals = df.groupby('Method', sort=False)[count_columns].sum().reset_index()
    totals['Market'] = 'Overall'
    totals['Mal_ratio'] = totals.N_malicious.div(totals.N_accounts.replace(0, np.nan)).fillna(0)
    df = pd.concat([df, totals], ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / 'figure3_plot_data.csv', index=False)
    pd.DataFrame(audit).to_csv(args.output / 'cluster_label_audit.csv', index=False)
    plt.style.use('seaborn-v0_8-colorblind')
    order = COUNTRIES + ['Overall']
    width = .8 / len(methods)
    for metric, (filename, title) in METRICS.items():
        fig, ax = plt.subplots(figsize=(10, 5))
        for index, label in enumerate(methods):
            values = df[df.Method.eq(label)].set_index('Market').loc[order, metric]
            ax.bar(np.arange(8) + width * (index - (len(methods)-1)/2),
                   values, width=width, label=label)
        ax.set_xticks(np.arange(8), DISPLAY, rotation=30, ha='right', fontsize=12)
        ax.set_title(f'Comparison of {title} Across Methods' if len(methods)>1
                     else title, fontsize=13)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(args.output / filename, dpi=500)
        plt.close(fig)
    (args.output / 'measurement_notes.txt').write_text(
        f'Patterns source: {args.patterns.resolve()}\n'
        f'Pattern transactions read: {transactions}\n'
        f'Pattern-positive account IDs: {len(positives)}\n'
        f'Account counting: {args.account_counting}\n'
        'Positive = endpoint of Is Laundering=1 transaction in patterns file.\n'
        'Unmatched does not establish benign status; no-hit clusters use this label source only.\n'
        'Overall counts sum countries; ratio = summed positives / summed accounts.\n'
        'No clusters are merged across countries or selected using ground truth.\n'
        'Input files must retain all clusters, including clusters without positive accounts.\n'
        + '\n'.join(f'{label}: {folder.resolve()}' for label, folder in methods.items()),
        encoding='utf-8')
    print(totals.to_string(index=False))
    print(f'Saved five plots and CSV audits to {args.output.resolve()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', action='append', metavar='LABEL=FOLDER')
    parser.add_argument('--patterns', type=Path,
                        default=Path('./data/HI-Small_patterns.txt.txt'))
    parser.add_argument('--account-counting', choices=['appearances', 'unique'],
                        default='appearances')
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent / 'figure3_from_clusters')
    main(parser.parse_args())
