import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ========= Step 1. Prepare the data =========
data = {
    "GraphName": ["United States", "Germany", "France", "Italy",
                  "Spain", "China", "Rest Countries", "Overall"],

    "LR_Separate_AUCROC": [0.9603, 0.9518, 0.9557, 0.9569, 0.9577, 0.9538, 0.9689, 0.9579],
    "LR_Separate_AUPRC": [0.2233, 0.2945, 0.2672, 0.2609, 0.2799, 0.2957, 0.5180, 0.3056],
    "LR_Separate_Type1": [0.0793, 0.1005, 0.0981, 0.0939, 0.0939, 0.0987, 0.0587, 0.0890],
    "LR_Separate_Type2": [0.0071, 0.0023, 0.0046, 0.0037, 0.0020, 0.0033, 0.0032, 0.0037],

    "LR_Together_AUCROC": [0.9599, 0.9488, 0.9561, 0.9568, 0.9571, 0.9542, 0.9688, 0.9574],
    "LR_Together_AUPRC": [0.2278, 0.2305, 0.2296, 0.2479, 0.2247, 0.2811, 0.4932, 0.2764],
    "LR_Together_Type1": [0.0793, 0.1006, 0.0984, 0.0941, 0.0943, 0.0990, 0.0591, 0.0893],
    "LR_Together_Type2": [0.0071, 0.0023, 0.0031, 0.0037, 0.0020, 0.0033, 0.0032, 0.0035],

    "SVM_Separate_AUCROC": [0.8928, 0.9520, 0.9487, 0.9472, 0.9547, 0.9008, 0.9781, 0.9392],
    "SVM_Separate_AUPRC": [0.3775, 0.3292, 0.3111, 0.3333, 0.3091, 0.3312, 0.6531, 0.3778],
    "SVM_Separate_Type1": [0.0022, 0.0013, 0.0024, 0.0013, 0.0025, 0.0007, 0.0175, 0.0040],
    "SVM_Separate_Type2": [0.7873, 0.9670, 0.9272, 0.9392, 0.9037, 0.9805, 0.4386, 0.8491],

    "SVM_Together_AUCROC": [0.9581, 0.9416, 0.9444, 0.9396, 0.9464, 0.9367, 0.9481, 0.9450],
    "SVM_Together_AUPRC": [0.3592, 0.3689, 0.3441, 0.3875, 0.3389, 0.3424, 0.6069, 0.3926],
    "SVM_Together_Type1": [0.0005, 0.0024, 0.0026, 0.0023, 0.0021, 0.0025, 0.0029, 0.0022],
    "SVM_Together_Type2": [0.9461, 0.8908, 0.8885, 0.8821, 0.8585, 0.9122, 0.8660, 0.8920],

    "RF_Separate_AUCROC": [0.9900, 0.9858, 0.9840, 0.9831, 0.9851, 0.9837, 0.9890, 0.9858],
    "RF_Separate_AUPRC": [0.8117, 0.7591, 0.7361, 0.7338, 0.7212, 0.7604, 0.8773, 0.7714],
    "RF_Separate_Type1": [0.0025, 0.0047, 0.0024, 0.0033, 0.0028, 0.0034, 0.0126, 0.0045],
    "RF_Separate_Type2": [0.3503, 0.4266, 0.5015, 0.4899, 0.5226, 0.4829, 0.2026, 0.4252],

    "RF_Together_AUCROC": [0.9911, 0.9870, 0.9871, 0.9851, 0.9883, 0.9869, 0.9909, 0.9881],
    "RF_Together_AUPRC": [0.8199, 0.7888, 0.7768, 0.7547, 0.7685, 0.7913, 0.8888, 0.7984],
    "RF_Together_Type1": [0.0027, 0.0042, 0.0040, 0.0034, 0.0039, 0.0041, 0.0032, 0.0037],
    "RF_Together_Type2": [0.3185, 0.3481, 0.3715, 0.4199, 0.3517, 0.3593, 0.2998, 0.3527],

    "MLP_Separate_AUCROC": [0.9777, 0.9647, 0.9651, 0.9690, 0.9687, 0.9659, 0.9811, 0.9703],
    "MLP_Separate_AUPRC": [0.5310, 0.3958, 0.3699, 0.3882, 0.3926, 0.3883, 0.6724, 0.4483],
    "MLP_Separate_Type1": [0.0448, 0.0799, 0.0689, 0.0671, 0.0652, 0.0784, 0.0555, 0.0657],
    "MLP_Separate_Type2": [0.1265, 0.1047, 0.1300, 0.1031, 0.1356, 0.0488, 0.0144, 0.0947],

    "MLP_Together_AUCROC": [0.9787, 0.9691, 0.9718, 0.9715, 0.9729, 0.9642, 0.9828, 0.9730],
    "MLP_Together_AUPRC": [0.5136, 0.4674, 0.4352, 0.4517, 0.4160, 0.4345, 0.7312, 0.4928],
    "MLP_Together_Type1": [0.0596, 0.0836, 0.0807, 0.0769, 0.0773, 0.0810, 0.0499, 0.0727],
    "MLP_Together_Type2": [0.0544, 0.0387, 0.0294, 0.0460, 0.0275, 0.0325, 0.0447, 0.0390],
}

df = pd.DataFrame(data)
methods = ["LR_Separate", "LR_Together", "SVM_Separate", "SVM_Together", "RF_Separate", "RF_Together", "MLP_Separate", "MLP_Together"]
metrics = ["AUCROC", "AUPRC", "Type1", "Type2"]

# ========= Step 2. Plot setup =========
plt.style.use("seaborn-v0_8-colorblind")
fig, axes = plt.subplots(2, 2, figsize=(15, 8))
axes = axes.flatten()

x = np.arange(len(df["GraphName"]))  # x locations
bar_width = 0.1

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#17becf", "#8c564b", "#7f7f7f"]
abcd = ['(a)', '(b)', '(c)', '(d)']
metr = ['Score', 'Score', 'Error', 'Error']
# ========= Step 3. Plot each metric =========
for i, metric in enumerate(metrics):
    ax = axes[i]
    for j, method in enumerate(methods):
        ax.bar(x + j * bar_width,
               df[f"{method}_{metric}"],
               width=bar_width,
               label=method if i == 0 else "",
               color=colors[j])

    if metric == "AUCROC":
        ax.set_ylim(0.90, 1.0)   # zoom in since values are high
    elif metric == "AUPRC":
        ax.set_ylim(0.0, 0.9)
    elif metric == "Type1":
        ax.set_ylim(0, 0.12)    # for small error rates
    elif metric == "Type2":
        ax.set_ylim(0, 1.05)    # since some values reach 1

    ax.set_xticks(x + bar_width * 2)
    ax.set_xticklabels(df["GraphName"], rotation=30, ha="right", fontsize=10)
    ax.set_ylabel(metric)
    ax.set_title(f"{abcd[i]} {metric} {metr[i]}", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[:len(methods)], labels[:len(methods)],
           loc="center right", bbox_to_anchor=(1.01, 0.5),
           fontsize=12, frameon=False)

# ========= Step 5. Adjust layout =========
plt.tight_layout(rect=[0, 0, 0.85, 1])
plt.savefig("grouped_barcharts_separate_vs_together.png", dpi=300, bbox_inches="tight")
plt.show()

