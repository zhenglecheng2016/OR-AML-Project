import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm


# ========= Step 1. Prepare the data =========
data = {
    "GraphName": [
    "United States",
    "Germany",
    "France",
    "Italy",
    "Spain",
    "China",
    "Rest Countries",
    "Overall"
],
    # ===== Logistic Regression =====
    "Logistic Regression_AUCROC": [0.9603, 0.9518, 0.9557, 0.9569, 0.9577, 0.9538, 0.9689, 0.9579],
    "Logistic Regression_AUPRC": [0.2233, 0.2945, 0.2672, 0.2609, 0.2799, 0.2957, 0.5180, 0.3056],
    "Logistic Regression_Type1": [0.0793, 0.1005, 0.0981, 0.0939, 0.0939, 0.0987, 0.0587, 0.0890],
    "Logistic Regression_Type2": [0.0071, 0.0023, 0.0046, 0.0037, 0.0020, 0.0033, 0.0032, 0.0037],

    # ===== SVM =====
    "SVM_AUCROC": [0.8928, 0.9520, 0.9487, 0.9472, 0.9547, 0.9008, 0.9781, 0.9392],
    "SVM_AUPRC": [0.3775, 0.3292, 0.3111, 0.3333, 0.3091, 0.3312, 0.6531, 0.3778],
    "SVM_Type1": [0.0022, 0.0013, 0.0024, 0.0013, 0.0025, 0.0007, 0.0175, 0.0040],
    "SVM_Type2": [0.7873, 0.9670, 0.9272, 0.9392, 0.9037, 0.9805, 0.4386, 0.8491],

    # ===== Random Forest: threshold 0.5 =====
    "Random Forest_AUCROC": [0.9900, 0.9858, 0.9840, 0.9831, 0.9851, 0.9837, 0.9890, 0.9858],
    "Random Forest_AUPRC": [0.8117, 0.7591, 0.7361, 0.7338, 0.7212, 0.7604, 0.8773, 0.7714],
    "Random Forest_Type1": [0.0025, 0.0047, 0.0024, 0.0033, 0.0028, 0.0034, 0.0126, 0.0045],
    "Random Forest_Type2": [0.3503, 0.4266, 0.5015, 0.4899, 0.5226, 0.4829, 0.2026, 0.4252],

    # ===== MLP + Focal =====
    "MLP+Focal_AUCROC": [0.9777, 0.9647, 0.9651, 0.9690, 0.9687, 0.9659, 0.9811, 0.9703],
    "MLP+Focal_AUPRC": [0.5310, 0.3958, 0.3699, 0.3882, 0.3926, 0.3883, 0.6724, 0.4483],
    "MLP+Focal_Type1": [0.0448, 0.0799, 0.0689, 0.0671, 0.0652, 0.0784, 0.0555, 0.0657],
    "MLP+Focal_Type2": [0.1265, 0.1047, 0.1300, 0.1031, 0.1356, 0.0488, 0.0144, 0.0947],

    # ===== Federated MLP + Focal: not reported in Table EC.9 =====
    "Federated MLP+Focal_AUCROC": [0.9780, 0.9633, 0.9667, 0.9670, 0.9664, 0.9625, 0.9791, 0.9690],
    "Federated MLP+Focal_AUPRC": [0.5136, 0.3867, 0.3485, 0.3757, 0.3379, 0.3865, 0.6804, 0.4327],
    "Federated MLP+Focal_Type1": [0.0615, 0.0848, 0.0835, 0.0789, 0.0787, 0.0856, 0.0462, 0.0741],
    "Federated MLP+Focal_Type2": [0.0542, 0.0748, 0.0495, 0.1015, 0.0752, 0.0477, 0.0949, 0.0711],

    # ===== Federated GNN + Focal: not reported in Table EC.9 =====
    "Federated GNN+Focal_AUCROC": [0.9798, 0.9659, 0.9692, 0.9703, 0.9712, 0.9626, 0.9762, 0.9707],
    "Federated GNN+Focal_AUPRC": [0.5035, 0.4381, 0.4063, 0.4774, 0.4025, 0.4246, 0.7241, 0.4823],
    "Federated GNN+Focal_Type1": [0.0353, 0.0622, 0.0587, 0.0542, 0.0571, 0.0619, 0.0389, 0.0526],
    "Federated GNN+Focal_Type2": [0.1864, 0.1719, 0.1692, 0.1784, 0.1836, 0.1980, 0.1827, 0.1814],

    # ===== ARC + Focal =====
    "ARC+Focal_AUCROC": [0.9777, 0.9747, 0.9772, 0.9781, 0.9797, 0.9691, 0.9862, 0.9775],
    "ARC+Focal_AUPRC": [0.5022, 0.5076, 0.4727, 0.4951, 0.4952, 0.4668, 0.7613, 0.5287],
    "ARC+Focal_Type1": [0.0393, 0.0455, 0.0471, 0.0452, 0.0432, 0.0476, 0.0308, 0.0427],
    "ARC+Focal_Type2": [0.1644, 0.1820, 0.1664, 0.1686, 0.1486, 0.2153, 0.1331, 0.1684],

    # ===== CARE + Focal =====
    "CARE+Focal_AUCROC": [0.9691, 0.9694, 0.9713, 0.9728, 0.9752, 0.9638, 0.9839, 0.9722],
    "CARE+Focal_AUPRC": [0.5014, 0.4439, 0.4095, 0.4658, 0.4586, 0.4298, 0.7352, 0.4920],
    "CARE+Focal_Type1": [0.0636, 0.0811, 0.0776, 0.0765, 0.0741, 0.0772, 0.0467, 0.0710],
    "CARE+Focal_Type2": [0.1529, 0.1526, 0.1275, 0.1213, 0.1210, 0.1448, 0.1312, 0.1359],

    # ===== Our Method =====
    "Our Method_AUCROC": [0.9830, 0.9791, 0.9792, 0.9784, 0.9809, 0.9759, 0.9865, 0.9804],
    "Our Method_AUPRC": [0.7135, 0.6047, 0.5638, 0.5678, 0.5246, 0.5131, 0.7791, 0.6095],
    "Our Method_Type1": [0.0513, 0.0720, 0.0704, 0.0670, 0.0657, 0.0713, 0.0416, 0.0628],
    "Our Method_Type2": [0.0534, 0.0421, 0.0387, 0.0571, 0.0334, 0.0325, 0.0415, 0.0427],
}

df = pd.DataFrame(data)

methods = [ "Logistic Regression", "SVM", "Random Forest", "MLP+Focal", "Federated MLP+Focal",
            "Federated GNN+Focal", "ARC+Focal", "CARE+Focal", "Our Method"]


num_methods = len(methods)
colors = cm.get_cmap("tab20", num_methods).colors

metrics = ["AUCROC", "AUPRC", "Type1", "Type2"]

# ========= Step 2. Plot setup =========
plt.style.use("seaborn-v0_8-colorblind")
fig, axes = plt.subplots(2, 2, figsize=(18, 9))
axes = axes.flatten()

x = np.arange(len(df["GraphName"]))
bar_width = 0.08

# ========= Step 3. Plot =========
for i, metric in enumerate(metrics):
    ax = axes[i]
    for j, method in enumerate(methods):
        ax.bar(
            x + j * bar_width,
            df[f"{method}_{metric}"],
            width=bar_width,
            color=colors[j],
            label=method if i == 0 else ""
        )

    ax.set_xticks(x + bar_width * (len(methods) / 2))
    ax.set_xticklabels(df["GraphName"], rotation=30, fontsize=15, ha="right")

    ax.set_ylabel(metric)


    if i in [0, 1]:
        ax.set_title(f"{metric} Score", fontweight="bold")
    else:
        ax.set_title(f"Type {i-1} Error", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    if metric == "AUCROC":
        ax.set_ylim(0.90, 1.0)
    elif metric == "AUPRC":
        ax.set_ylim(0.0, 0.9)
    elif metric == "Type1":
        ax.set_ylim(0.0, 0.12)
    else:
        ax.set_ylim(0.0, 1.05)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center right",  fontsize=11, bbox_to_anchor=(1.00, 0.54))

plt.tight_layout(rect=[0, 0, 0.88, 1])
plt.savefig("grouped_barcharts_with_legend.png", dpi=500, bbox_inches="tight")
plt.show()


# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
#
# # ========= Step 1. Prepare the data =========
# data = {
#     "GraphName": ["United States", "Germany", "France", "Italy",
#                   "Spain", "China", "Rest Countries", "Overall"],
#
#     "Our Method_AUCROC": [0.9821, 0.9769, 0.9783, 0.9776, 0.9786, 0.972, 0.9867, 0.9799],
#     "Our Method_AUPRC": [0.6881, 0.5544, 0.5299, 0.5363, 0.5026, 0.4716, 0.7854, 0.6046],
#     "Our Method_Type1": [0.0528, 0.0729, 0.0732, 0.0671, 0.0688, 0.0733, 0.04, 0.0619],
#     "Our Method_Type2": [0.0636, 0.0657, 0.0413, 0.0753, 0.0507, 0.0477, 0.0666, 0.06],
#
#     "Logistic Regression_AUCROC": [0.96061, 0.95126, 0.95474, 0.95594, 0.95750, 0.95166, 0.97098, 0.95753],
#     "Logistic Regression_AUPRC": [0.22623, 0.28818, 0.24922, 0.26477, 0.25988, 0.31199, 0.51978, 0.30286],
#     "Logistic Regression_Type1": [0.07944, 0.10065, 0.09772, 0.09484, 0.09398, 0.09674, 0.05762, 0.08871],
#     "Logistic Regression_Type2": [0.00762, 0.00202, 0.00413, 0.00327, 0.00175, 0.05636, 0.00425, 0.01134],
#
#     "SVM_AUCROC": [0.96674, 0.95816, 0.95540, 0.96230, 0.95610, 0.93518, 0.97048, 0.95777],
#     "SVM_AUPRC": [0.30921, 0.31858, 0.28028, 0.32243, 0.21963, 0.30813, 0.56065, 0.33127],
#     "SVM_Type1": [0.0, 0.00042, 0.0, 0.00171, 0.0, 0.00005, 0.05088, 0.00758],
#     "SVM_Type2": [1.0, 0.99899, 1.0, 0.94108, 1.0, 1.0, 0.12606, 0.86659],
#
#     "Random Forest_AUCROC": [0.98806, 0.97968, 0.98093, 0.97980, 0.98207, 0.97247, 0.98697, 0.98143],
#     "Random Forest_AUPRC": [0.79218, 0.62640, 0.70625, 0.69098, 0.63409, 0.60705, 0.81765, 0.69637],
#     "Random Forest_Type1": [0.00199, 0.00514, 0.00180, 0.00194, 0.00234, 0.00452, 0.02031, 0.00544],
#     "Random Forest_Type2": [0.41129, 0.61678, 0.59835, 0.62684, 0.71154, 0.66474, 0.18697, 0.54522],
#
#     "MLP+Focal_AUCROC": [0.9742, 0.9648, 0.9621, 0.9670, 0.9663, 0.9573, 0.9777, 0.9671],
#     "MLP+Focal_AUPRC": [0.4743, 0.3849, 0.3214, 0.3834, 0.3344, 0.3435, 0.6357, 0.4111],
#     "MLP+Focal_Type1": [0.0523, 0.0787, 0.0748, 0.0575, 0.0602, 0.0742, 0.0550, 0.0647],
#     "MLP+Focal_Type2": [0.1004, 0.1052, 0.1142, 0.2062, 0.1923, 0.1618, 0.0297, 0.1300],
#
#     "Federated MLP+Focal_AUCROC": [0.9777,  0.9647,  0.9664,  0.9676,  0.9665,  0.9642,  0.9788,  0.9694],
#     "Federated MLP+Focal_AUPRC": [0.5043,  0.3873,  0.3439,  0.3899,  0.3402,  0.4008,  0.6648,  0.4330],
#     "Federated MLP+Focal_Type1": [0.0538,  0.0782,  0.0755,  0.0697,  0.0709,  0.0785,  0.0443,  0.0673],
#     "Federated MLP+Focal_Type2": [0.0869,  0.0981,  0.0784,  0.1260,  0.0909,  0.0621,  0.1133,  0.0937],
#
#     "Federated GCN+Focal_AUCROC": [0.9800, 0.9676, 0.9705, 0.9712, 0.9719, 0.9646, 0.9771, 0.9718],
#     "Federated GCN+Focal_AUPRC": [0.4960, 0.4547, 0.4068, 0.4773, 0.4013, 0.4397, 0.7288, 0.4864],
#     "Federated GCN+Focal_Type1": [0.0357, 0.0631, 0.0598, 0.0562, 0.0591, 0.0612, 0.0382, 0.0533],
#     "Federated GCN+Focal_Type2": [0.1828, 0.1618, 0.1541, 0.1735, 0.1731, 0.1835, 0.1813, 0.1729]
# }
#
# df = pd.DataFrame(data)
# methods = ["Our Method", "Logistic Regression", "SVM", "Random Forest", "MLP+Focal", 'Federated MLP+Focal', 'Federated GCN+Focal']
# metrics = ["AUCROC", "AUPRC", "Type1", "Type2"]
#
# # ========= Step 2. Plot setup =========
# plt.style.use("seaborn-v0_8-colorblind")
# fig, axes = plt.subplots(2, 2, figsize=(15, 8))
# axes = axes.flatten()
#
# x = np.arange(len(df["GraphName"]))  # x locations
# bar_width = 0.12
#
# colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#17becf", "#8c564b"]
#
# # ========= Step 3. Plot each metric =========
# for i, metric in enumerate(metrics):
#     ax = axes[i]
#     for j, method in enumerate(methods):
#         ax.bar(x + j * bar_width,
#                df[f"{method}_{metric}"],
#                width=bar_width,
#                label=method if i == 0 else "",
#                color=colors[j])
#
#     if metric == "AUCROC":
#         ax.set_ylim(0.9, 1.0)   # zoom in since values are high
#     elif metric == "AUPRC":
#         ax.set_ylim(0.0, 0.9)
#     elif metric == "Type1":
#         ax.set_ylim(0, 0.12)    # for small error rates
#     elif metric == "Type2":
#         ax.set_ylim(0, 1.05)    # since some values reach 1
#
#     ax.set_xticks(x + bar_width * 2)
#     ax.set_xticklabels(df["GraphName"], rotation=30, ha="right", fontsize=10)
#     ax.set_ylabel(metric)
#     ax.set_title(f"{metric} Comparison", fontsize=12, fontweight="bold")
#     ax.grid(axis="y", linestyle="--", alpha=0.7)
#
# handles, labels = axes[0].get_legend_handles_labels()
# fig.legend(handles[:len(methods)], labels[:len(methods)],
#            loc="center right", bbox_to_anchor=(1.01, 0.5),
#            fontsize=12, frameon=False)
#
# # ========= Step 5. Adjust layout =========
# plt.tight_layout(rect=[0, 0, 0.85, 1])
# plt.savefig("grouped_barcharts_with_legend.png", dpi=300, bbox_inches="tight")
# plt.show()
#
