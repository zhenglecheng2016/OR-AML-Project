import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

# ===== Step 1: Load the updated data =====
data = """GraphName	Cross-bank PPR	PPR + v_cross	PPR + weighted transition matrix	PPR	Cross-bank PPR.1	PPR + v_cross.1	PPR + weighted transition matrix.1	PPR.1	Cross-bank PPR.2	PPR + v_cross.2	PPR + weighted transition matrix.2	PPR.2	Cross-bank PPR.3	PPR + v_cross.3	PPR + weighted transition matrix.3	PPR.3	Cross-bank PPR.4	PPR + v_cross.4	PPR + weighted transition matrix.4	PPR.4
US Bank	78	89	203	167	113	118	173	173	395	463	1048	845	0.286075949	0.254859611	0.165076336	0.204733728	10	11	85	62
Germany Bank	45	46	56	55	70	58	38	55	226	235	266	286	0.309734513	0.246808511	0.142857143	0.192307692	2	4	27	17
France Bank	42	42	55	38	55	45	40	27	213	210	258	184	0.258215962	0.214285714	0.15503876	0.14673913	9	16	21	17
Italy Bank	37	26	25	28	60	42	11	29	186	134	110	134	0.322580645	0.313432836	0.1	0.21641791	0	2	14	10
Spain Bank	30	31	23	20	35	44	14	6	145	149	100	95	0.24137931	0.295302013	0.14	0.063157895	4	3	7	15
China Bank	32	33	23	28	49.0	51.0	20.0	30.0	167.0	173.0	115.0	142.0	0.293413174	0.294797688	0.173913043	0.211267606	1	2	9	13
Rest Countries	22	20	19	21	38	24	24	25	114	103	93	104	0.333333333	0.233009709	0.258064516	0.240384615	1	3	3	4
Overall	286	287	404	357	420	382	320	345	1446	1467	1990	1790	0.290456432	0.260395365	0.16080402	0.19273743	27	41	166	138
"""
# df = pd.read_excel('.././results/large_dataset/PPR_results/PPR Results.xlsx')
df = pd.read_csv(StringIO(data), sep='\t')

# ===== Step 2: Define structure =====
methods = ['Cross-bank PPR', 'PPR + v_cross', 'PPR + weighted transition matrix', 'PPR']
metrics = {
    '#Cluster': [f"{m}" for m in methods],
    '#Anomalies': [f"{m}.1" for m in methods],
    '#Account': [f"{m}.2" for m in methods],
    'Anomaly Ratio': [f"{m}.3" for m in methods],
    '#NoAnomalyCluster': [f"{m}.4" for m in methods]
}
title_metrics = {
    '#Cluster': 'Number of Clusters',
    '#Anomalies': 'Total Number of Malicious Accounts in All Clusters',
    '#Account': 'Number of Accounts',
    'Anomaly Ratio': 'Ratio of Malicious Accounts',
    '#NoAnomalyCluster': 'Number of Clusters Without Any Malicious Accounts'
}

# ===== Step 3: Plot grouped bar charts =====
plt.style.use('seaborn-v0_8-colorblind')
x = range(len(df['GraphName']))

for metric, cols in metrics.items():
    plt.figure(figsize=(10, 5))
    bar_width = 0.2
    offsets = [-1.5, -0.5, 0.5, 1.5]

    for i, method in enumerate(methods):
        plt.bar(
            [p + bar_width * offsets[i] for p in range(len(df))],
            df[cols[i]],
            width=bar_width,
            label=method
        )

    plt.xticks(range(len(df)), df['GraphName'], rotation=30, ha='right', fontsize=16)
    # plt.ylabel(metric)
    plt.title(f'Comparison of {title_metrics[metric]} Across Methods', fontsize=16)
    plt.legend()
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'{metric}.png', dpi=500)
