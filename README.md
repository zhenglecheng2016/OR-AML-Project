# Code and data for "Detecting Coordinated Behavior in Fragmented Networks"

This folder contains the available code, saved data splits, checkpoints, raw outputs and commands for the manuscript. The exhibit descriptions below are retained from the supplied draft.
The review is double-anonymous: keep author names, user names and institutional paths out of the files, the logs and the ReadMe.

## Contents

The journal recommends this layout (https://orjournal.github.io/InstructionsForAuthors.html):

- `src/` source code: the federated detector, the cross-market PPR operator, the baselines, the intervention layer
- `data/` the scripts that build the subset and the seven market graphs from the public benchmark, and the split of the edges
- `scripts/` one script per table or figure, or per group of them, as listed below
- `results/` the raw outputs behind the tables and figures, and the logs of the reported runs
- `docs/` anything further
- `README`, `LICENSE` (the journal asks for one; it suggests MIT for software)

## Requirements

- Software: Python 3.12 is supported by the preparation environment. Install `requirements.txt`; select a PyTorch Geometric build compatible with your PyTorch and accelerator. Exact package versions used for the reported runs are not available.
- Hardware and elapsed times for the reported runs are not available. Detector inference, 2,000-draw bootstrap and intervention RL are the longest commands; use a machine with enough memory for the seven graph archives.
- Commands below use a Linux shell and paths relative to this directory. The graph loaders currently call `.cuda()`, so graph-model and RF commands require a CUDA-capable GPU and a compatible PyTorch/PyTorch Geometric installation.

## Data

The study uses the public IBM synthetic benchmark for anti-money laundering (Altman et al. 2023). The included `data/new_transactions.csv` is the processed 873,569-row subset; the original benchmark is linked from the [IBM AML-Data repository](https://github.com/IBM/AML-Data/blob/main/README.md). The included split archives can be used directly, so downloading the original benchmark is not needed to rerun downstream experiments.
The subset of 873,569 transactions among 73,220 accounts and the seven market graphs are built by `data/build/graph_partition_without_distribution_shift_random_split_fixed_min_max.py`, with the bank lists in `data/sorted_bank_dict.pkl` and accounts in `data/HI-Small_accounts.csv`.
Split of the edges: the main run trains on 20 percent of the edges of each market and tests on 80 percent.
Random seed: 42 for the controlled study, the score and noise diagnostics, and the benchmark discovery and bootstrap runs.

## Notice
Due to the file size restriction in GitHub, we have to zip some large files. Please unzip the following files first:
```bash
unzip results.zip
unzip data/HI-Small_accounts.csv.zip
unzip data/new_transactions.csv.zip
```




## How to reproduce the tables and figures

Every table and figure of the paper and of the e-companion is listed with its page in the submitted PDFs. The last column is to be filled with the command and the output file.

| Item | Page | Content | Script or command, output file |
| --- | --- | --- | --- |
| Table 1 | 3 | Representative laundering typologies, their network signatures, and their relation to the... | Conceptual table in manuscript; no experiment. |
| Table 2 | 22 | The seven markets of the benchmark subset: what each market observes. | Saved graphs: `data/benchmark_20_80/`; source `data/build/`. Run [data audit](#data-and-splits). |
| Figure 1 | 23 | Controlled planted-group study: precision at the oracle budget, ranked by raw r_u. Curves... Image file: `Figure8_raw.png`. | `python ./src/synthetic/experiment_A_vcross_new.py --output ./results/generated_synthetic --reps 30 --seed 42`; `results/synthetic/cell_summary.csv` |
| Table 3 | 25 | Recovery of a laundering group from k known members on the benchmark (percent). | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table 4 | 27 | Known members from the home market and from other markets at lambda = 0.1: precision at the common... | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table 5 | 28 | Threshold-based recovery decomposed into supplied seeds and discoveries. | [discovery command](#threshold-and-budget-discovery); `results/reruns_corrected/discovery/` |
| Table 6 | 29 | Budget-matched discovery of malicious non-seed accounts: malicious accounts among those... | [discovery and item 4 commands](#threshold-and-budget-discovery); `results/generated_item4/` |
| Figure 2 | 31 | Laundering structures in merged clusters: six illustrative cases from the run of the... Image files: `Interpretability_figure/fan-out.png`, `Interpretability_figure/fan-out_2.png`, `Interpretability_figure/loop.png`, `Interpretability_figure/loop_2.png`, `Interpretability_figure/gather_scatter.png`, `Interpretability_figure/gather_scatter_fan_out.png`. | Six named panels in `results/figures/Figure2/`; [merge and drawing command](#figure-2). |
| Table 7 | 32 | Local versus federated detector: AUPRC on identical test edges. | [fresh score export and paired AUPRC commands](#detector-scores-and-diagnostics); `results/generated_auprc/detector_comparison.csv` |
| Table 8 | 33 | The detector with and without the graph-cut loss (error rates at threshold 0.5). | [Two fresh `main.py` training commands](#graph-cut-and-label-propagation); outputs under `results/generated_table8_*/`. |
| Table EC.1 | ec1 | Empirical findings: where they are reported, comparisons and uncertainty. | Manuscript synthesis; no separate experiment. |
| Table EC.2 | ec2 | Settings and uncertainty quantification of the experiments. | Manuscript methodology table; no separate experiment. |
| Table EC.3 | ec4 | Collapsing repeated transfers into edges: transactions, edges and labels by market. | Descriptive statistics from the included transaction CSV and seven saved graphs; no separate experiment command. |
| Table EC.4 | ec5 | Training and test edges by market, and test edges whose account pair is a training edge in... | [Cross-market audit command](#baselines-and-audits); output `results/generated_audit_detector/cross_market_exclusions.csv`. |
| Table EC.5 | ec5 | Local versus federated detector: AUPRC with intervals, on all test edges and with cross-market... | [fresh score export and paired AUPRC commands](#detector-scores-and-diagnostics); `results/generated_auprc/detector_comparison.csv` |
| Table EC.6 | ec6 | Statistics of the transaction amount by market. For each statistic, is the pooled (Overall)... | Descriptive statistics from the included transaction CSV; no separate experiment command. |
| Table EC.7 | ec6 | The proposed detector in the run under global-level normalization and in the main run... | [Global-normalization graph builder and detector commands](#global-normalization); 20/80 split. |
| Table EC.8 | ec7 | Detection under market-level normalization, which induces subpopulation shift, and under... | [Normalization comparison commands](#normalization-comparison) use the baseline scripts, `federated_MLP.py`, and `main.py`. |
| Table EC.9 | ec8 | Learners trained separately in each market (Panel A) and once on the pooled training edges... | [Complete baseline commands](#baselines-and-audits) for LR, SVM, RF and MLP. |
| Table EC.10 | ec9 | Oracle-budget precision by seed count: raw score / degree-normalized score. | `python ./src/synthetic/experiment_A_vcross_new.py --output ./results/generated_synthetic --reps 30 --seed 42`; `results/synthetic/cell_summary.csv` |
| Figure EC.1 | ec9 | The same controlled experiment as Figure 1, ranked by r_u/d_u with... Image file: `Figure8_degree.png`. | `python ./src/synthetic/experiment_A_vcross_new.py --output ./results/generated_synthetic --reps 30 --seed 42`; `results/synthetic/cell_summary.csv` |
| Table EC.11 | ec10 | Post-clipping score quantities in the controlled noise sweep. | `python ./src/synthetic/experiment_A_vcross_new.py --output ./results/generated_synthetic --reps 30 --seed 42`; `results/synthetic/cell_summary.csv` |
| Table EC.12 | ec11 | Annotated group-size distribution globally and within each market graph. | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.13 | ec11 | Members of each annotated group in the local and shared-evidence seed sets of the... | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.14 | ec12 | Known-member group recovery at the oracle budget L : all mixing weights (percent). | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.15 | ec12 | Paired differences in known-member group precision (percentage points). | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.16 | ec12 | Known-member group recovery and the restart probability a, at =0.1 (percent). | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.17 | ec13 | Known members from the home market and from other markets, PPR: all mixing weights (percent). | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.18 | ec13 | Known members from the home market and from other markets, one-hop tracing: all mixing weights... | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.19 | ec14 | Known members from the home market and from other markets: all rules at =0.1 (percent). | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.20 | ec14 | Group recovery from the members contained in the seed sets of the threshold-based runs, at =0.1... | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.21 | ec15 | Selected seed counts and restart concentration in the threshold-based benchmark runs. | [group recovery command](#group-recovery); `results/group_recovery_extensions/` |
| Table EC.22 | ec17 | Benchmark detector diagnostics: illicit-edge score dispersion, within-group mean, pooled... | [Score diagnostics commands](#detector-scores-and-diagnostics); output `results/generated_score_quantities/panelA_score_quantities.csv`. |
| Table EC.23 | ec17 | Federated test-edge background means, score contrasts, and class dispersion. | [Score diagnostics commands](#detector-scores-and-diagnostics); output `results/generated_score_quantities/panelA_score_quantities.csv`. |
| Figure EC.2 | ec18 | Threshold-based runs by market: cross-market PPR, seeds-only PPR (PPR with cross-market seeds), weighted PPR... Image files: `Account.png`, `Anomalies.png`, `NoAnomalyCluster.png`, `Anomaly_Ratio.png`. | Corrected-checkpoint images and raw plot data: `results/figures/FigureEC2/`. Plotter: `src/plotting/plot_figure3_from_clusters.py`. |
| Table EC.24 | ec18 | Threshold-based runs: malicious-account ratios by market and totals. | [discovery command](#threshold-and-budget-discovery); `results/reruns_corrected/discovery/` |
| Table EC.25 | ec21 | Budget-matched account discovery on common non-seed candidates. | [discovery and item 4 commands](#threshold-and-budget-discovery); `results/generated_item4/` |
| Table EC.26 | ec22 | Paired differences in overall precision, with conditional 95% bootstrap intervals. | [discovery and item 4 commands](#threshold-and-budget-discovery); `results/generated_item4/` |
| Figure EC.3 | ec22 | Recovery and cluster quality of the threshold-based runs under varying mixing weights... Image files: `Figure3_lambda_sigma_0.png`, `Figure3_lambda_sigma_0.8.png`. | [noise commands](#sensitivity-and-noise); `results/reruns_corrected/noise/` |
| Table EC.27 | ec23 | Post-clipping benchmark operator scores: =0 / =0.8. | [noise commands](#sensitivity-and-noise); `results/reruns_corrected/noise/` |
| Figure EC.4 | ec24 | Sensitivity to the restart probability, a0.10,0.15,0.20, at seed threshold 0.85. Counts are... Image file: `Figure5_table21_sensitivity.png`. | [sensitivity commands](#sensitivity-and-noise); `results/generated_sensitivity/` |
| Figure EC.5 | ec25 | Sensitivity to the seed threshold, _ seed 0.70,0.80,0.85,0.90, at restart probability 0.10.... Image file: `Figure6_table21_sensitivity.png`. | [sensitivity commands](#sensitivity-and-noise); `results/generated_sensitivity/` |
| Figure EC.6 | ec25 | Sensitivity to the restart probability (top), the seed threshold (middle) and the share of... Image file: `Figure7_table21_sensitivity.png`. | [sensitivity commands](#sensitivity-and-noise); `results/generated_sensitivity/` |
| Figure EC.7 | ec26 | The detector and eight baselines, grouped by the split of their runs: AUCROC, AUPRC and error... Image file: `baseline_comparison_by_split.png`. | [JSON-based plotting command](#figure-ec7); bundled figure in `results/figures/FigureEC7/`. |
| Table EC.28 | ec27 | Random forests and the federated detector at threshold 0.5 and at matched alert volume. | [RF commands](#baselines-and-audits); evaluate both decision rules on the current benchmark split. |
| Table EC.29 | ec27 | Random forests and the federated detector with cross-market copies excluded. | [RF and cross-market audit commands](#baselines-and-audits); evaluate after excluding training-pair copies. |
| Table EC.30 | ec28 | Leave-one-market-out evaluation. | [Three corrected leave-one-market-out commands](#leave-one-market-out); all-market reference from the four-epoch run in Table EC.31. |
| Table EC.31 | ec29 | Communication frequency and performance in federated training. | [Four fresh `main.py` training commands](#communication-frequency), holding the total budget at 4,000 local epochs. |
| Table EC.32 | ec29 | Super-node summaries: the mean of the neighbor embeddings (main run) against their mean and... | [Mean and mean-plus-variance commands](#super-node-summary). |
| Table EC.33 | ec30 | Full data: the proposed method and a GNN with focal loss. | Proposed method and standalone [GNN with focal loss command](#full-data). |
| Table EC.34 | ec30 | The seven markets in the full data: accounts, transactions and edges. | Descriptive statistics from `data/full_graphs/`; no model training command. |
| Table EC.35 | ec31 | Detection performance without and with label propagation (error rates at threshold 0.5). | [Single `main.py` evaluation command](#graph-cut-and-label-propagation); two CSVs under `results/generated_table_ec35/`. |
| Table EC.36 | ec32 | Intervention with a common fixed threshold and with learned thresholds, by market (simulated). | [intervention command](#intervention); `results/intervention_reference/` |

## Run setup

From the `new_demo` directory on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch/PyTorch Geometric pair appropriate for your GPU before running graph-model or RF commands. Commands below write new outputs to `results/generated_*`. Evaluation commands recompute scores from the bundled corrected detector checkpoint; training commands fit new models. The bundled checkpoint's SHA-256 is `0c84c5812df2302f9061ca870ca01c6a8f69973b1be626c497f6345d4c7061ef`. Saved direct-run discovery and noise outputs are in `results/reruns_corrected/`; group recovery outputs are in `results/group_recovery_extensions/`. File hashes are in `docs/BUNDLE_MANIFEST.csv`.

### Data and splits

The saved `data/benchmark_20_80/` and `data/benchmark_10_90/` archives are sufficient for downstream commands. To rebuild the 20/80 subset from the included CSV and bank registry, run:

```bash
python ./data/build/graph_partition_without_distribution_shift_random_split_fixed_min_max.py
```

This writes `data/rebuilt_benchmark_20_80/`. The preprocessing script collapses repeated ordered account pairs according to its code; use the saved archives for the reported split. The archive itself records the train/test masks. The full raw IBM file is not included.

The seven graph loaders in `src/` now recompute node propagation from the selected graph. The demo does not read saved `_xlist.npz` files.

### Figure 2

The source is `src/merge_cluster_results_visualization.py`. Its merge step reads the seven market `.pkl` files in `data/figure2/`; its drawing step reads the supplied annotated text. The merge step does not generate that text. The command below has been tested and produces `merged_clusters.pkl` and one `cluster_1_visualization.png`. The six named panels supplied in `results/best_clustering/good_results` are bundled in `results/figures/Figure2/`. The current annotation covers one cluster, so reproducing all six named panels from source requires the other selected cluster annotations.

```bash
python ./src/merge_cluster_results_visualization.py --mode both --pkl-dir ./data/figure2 --patterns ./data/HI-Small_patterns.txt.txt --visualization-text ./data/figure2/merged_clusters_visualization.txt --output-dir ./results/generated_figure2
```

### Graph cut and label propagation

Table 8 requires two separately trained checkpoints. Passing `--coef_graphcut 0` while loading an existing checkpoint would only evaluate that checkpoint. The demo adds `--force-train` and separate output paths:

```bash
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --coef_graphcut 0.5 --local-epochs 8 --fed-rounds 1500 --force-train --save_model_path ./results/generated_table8_with_cut/model_weights.pth --output-dir ./results/generated_table8_with_cut
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --coef_graphcut 0 --local-epochs 8 --fed-rounds 1500 --force-train --save_model_path ./results/generated_table8_without_cut/model_weights.pth --output-dir ./results/generated_table8_without_cut
```

Each run writes `detector_without_label_propagation.csv` and `evaluation_results_after_label_propagation.csv` to its own output directory. The no-LP file has separate `Overall (macro)` and `Overall (pooled)` rows. The per-round `evaluation_results.csv` is also saved.

Table EC.35 evaluates the included corrected checkpoint on the same split and writes both no-LP and LP CSVs:

```bash
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --save_model_path ./data/checkpoints/model_weights.pth --output-dir ./results/generated_table_ec35
```

For Table EC.35, compare the per-market rows and the pooled overall row in the no-LP CSV with `Overall` in the LP CSV.

### Global normalization

The supplied global-min/max partition script reads the included transaction CSV and bank registry and writes graph NPZs with `test_size=0.80`, as confirmed for Table EC.7.

```bash
python ./data/build/graph_partition_without_distribution_shift_random_split_global_min_max.py
python ./src/main.py --dataset_path ./data/generated_global_min_max/ --coef_graphcut 0.5 --force-train --save_model_path ./results/generated_table_ec7_global/model_weights.pth --output-dir ./results/generated_table_ec7_global
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --save_model_path ./data/checkpoints/model_weights.pth --output-dir ./results/generated_table_ec7_fixed
```

### Communication frequency

The appendix specifies a fixed 4,000-local-epoch budget at aggregation intervals of 1, 2, 4 and 8 epochs. The previous Demo README's 1,500-round commands do not match this setting. `main.py` iterates `range(1, fed_rounds)`, so its `--fed-rounds` argument must be one greater than the intended number of aggregations:

```bash
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --local-epochs 1 --fed-rounds 4001 --force-train --save_model_path ./results/generated_ec31_epochs1/model_weights.pth --output-dir ./results/generated_ec31_epochs1
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --local-epochs 2 --fed-rounds 2001 --force-train --save_model_path ./results/generated_ec31_epochs2/model_weights.pth --output-dir ./results/generated_ec31_epochs2
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --local-epochs 4 --fed-rounds 1001 --force-train --save_model_path ./results/generated_ec31_epochs4/model_weights.pth --output-dir ./results/generated_ec31_epochs4
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --local-epochs 8 --fed-rounds 501 --force-train --save_model_path ./results/generated_ec31_epochs8/model_weights.pth --output-dir ./results/generated_ec31_epochs8
```

Table EC.31 reports an equal-market mean. Use the seven per-market rows or `Overall (macro)` from each run's `detector_without_label_propagation.csv`.

### Leave-one-market-out

The commands in the previous Demo README pass `--country_out`, but that flag was only defined in its script and never used. The packaged copy now excludes the named market from federated training and evaluates the resulting model on all seven test sets. The all-market comparison is the four-epoch, 1,000-aggregation run above. Each excluded-market run uses the same 4,000-local-epoch budget and writes `heldout_evaluation.csv`. Its `Overall` row is the equal-market mean used in Table EC.30; `Overall (pooled)` is additionally reported.

```bash
python ./src/leave_one_out/main.py --dataset_path ./data/benchmark_20_80/ --country_out 'US bank' --local-epochs 4 --fed-rounds 1001 --force-train --output-dir ./results/generated_ec30_leave_us
python ./src/leave_one_out/main.py --dataset_path ./data/benchmark_20_80/ --country_out 'Germany Bank' --local-epochs 4 --fed-rounds 1001 --force-train --output-dir ./results/generated_ec30_leave_germany
python ./src/leave_one_out/main.py --dataset_path ./data/benchmark_20_80/ --country_out 'China Bank' --local-epochs 4 --fed-rounds 1001 --force-train --output-dir ./results/generated_ec30_leave_china
```

### Super-node summary

The mean column in Table EC.32 is the main corrected checkpoint; evaluate it without label propagation. The mean-and-variance variant in `src/supernode/` trains its own 8-local-epoch, 1,500-round model. Compare the seven market rows and their equal-market mean from the final round of its `evaluation_results.csv` with `Overall (macro)` of the main run. A standalone mean-only training variant is also supplied for inspection.

```bash
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --save_model_path ./data/checkpoints/model_weights.pth --output-dir ./results/generated_ec32_mean
python ./src/supernode/adjust_supernode_moment_main.py --dataset ./data/benchmark_20_80/ --local-epochs 8 --fed-rounds 1500 --output-dir ./results/generated_ec32_mean_variance
```

### Group recovery

Tables 3–4 and EC.12–EC.21 use one evaluator. It also generates the newer bidirectional PPR and local2k comparisons.

```bash
python ./src/group_recovery/evaluate_group_recovery.py --project ./src --helper './src/Theorem validation code/experiment_B_new.py' --weights ./data/checkpoints/model_weights.pth --patterns ./data/HI-Small_patterns.txt.txt --dataset ./data/benchmark_20_80 --accounts ./data/HI-Small_accounts.csv --partition-source ./data/build/graph_partition_without_distribution_shift_random_split_fixed_min_max.py --seed-threshold 0.85 --label-weight 0.1 --output ./results/generated_group_recovery --experiments known pooling deployed --ks 1 2 3 5 --lambdas 0 0.1 0.5 1 --alphas 0.1 0.3 0.5 0.8 --local2k-ks 1 2 3 --subsets 10 --bootstrap 2000 --seed 42 --score-mode federated
```

The direct corrected-checkpoint group recovery results are in `results/group_recovery_extensions/` (the large per-trial file is omitted to keep the bundle manageable).

### Threshold and budget discovery

```bash
python ./src/discovery/evaluate_B2_budget_discovery.py --project ./src --helper './src/Theorem validation code/experiment_B_new.py' --dataset ./data/benchmark_20_80 --weights ./data/checkpoints/model_weights.pth --output ./results/generated_discovery --budgets 500 1000 1500 2000 --bootstrap 2000 --threshold 0.85 --label-weight 0.1 --edge-weight 0.1 --a 0.1 --seed 42 --verify-threshold
```

After generating fresh scores with the command below, the exact-solver/joint-restart extension is:

```bash
python ./src/item4/evaluate_item4.py --reference ./results/generated_discovery --score-cache ./results/generated_scores --output ./results/generated_item4 --ppr-mode consistent
```

### Detector scores and diagnostics

Regenerate scores from the included checkpoint before any script that reads `--cache`. The directory name `generated_scores` denotes newly computed scores, not a bundled saved score file. The exporter verifies the checkpoint and split provenance.

```bash
python ./src/benchmark_revision_tools/export_score_cache.py --project ./src --dataset ./data/benchmark_20_80 --weights ./data/checkpoints/model_weights.pth --patterns ./data/HI-Small_patterns.txt.txt --local-checkpoints ./data/checkpoints/local_checkpoints.json --output ./results/generated_scores --seed 42
python ./src/detector/paired_auprc.py --cache ./results/generated_scores --output ./results/generated_auprc --draws 2000 --seed 42
python ./src/diagnostics/score_model_quantities.py --cache ./results/generated_scores --output ./results/generated_score_quantities --repeats 10 --seed 42
python ./src/diagnostics/complete_checkpoint_results.py panel-a --cache ./results/generated_scores --output ./results/generated_panel_a --draws 20000 --seed 42
```

### Sensitivity and noise

```bash
python ./src/sensitivity/rerun_table21_sensitivity.py --project ./src --dataset ./data/benchmark_20_80 --reference ./results/generated_discovery --weights ./data/checkpoints/model_weights.pth --output ./results/generated_sensitivity
python ./src/sensitivity/plot_table21_sensitivity.py --input ./results/generated_sensitivity
python ./src/noise/generate_figure3_B2_noise_sigma.py --project ./src --dataset ./data/benchmark_20_80 --weights ./data/checkpoints/model_weights.pth --output ./results/generated_noise --sigmas 0 0.8 --lambdas 0.1 0.3 0.5 1 --repeats 10 --seed 42 --seed-threshold 0.85 --cross-label-weight 0.1 --ppr-alpha 0.1
python ./src/noise/regenerate_figures.py --noise-dir ./results/generated_noise --output ./results/generated_noise_figures
```

The first sensitivity command scores the checkpoint directly. Its reference argument is the newly generated Table 21 discovery run.

### Baselines and audits

The two baseline scripts copied from `Demo/baseline` execute Logistic Regression, SVM, RF, and MLP. They use the included benchmark split in these commands and write each method's CSV beside the RF output. Federated MLP is in `src/baseline/federated_MLP.py`; the proposed detector is in `src/main.py`.

```bash
python ./src/baseline/Baseline_model_separate.py --dataset_path ./data/benchmark_20_80/ --detector-weights ./data/checkpoints/model_weights.pth --rf-output ./results/generated_ec9_baselines/rf_separate.csv
python ./src/baseline/Baseline_model_together.py --dataset_path ./data/benchmark_20_80/ --detector-weights ./data/checkpoints/model_weights.pth --rf-output ./results/generated_ec9_baselines/rf_together.csv
python ./src/audit/audit_cross_market_metrics.py detector --cache ./results/generated_scores --output ./results/generated_audit_detector
python ./src/audit/audit_cross_market_metrics.py rf --cache ./results/generated_scores --dataset ./data/benchmark_20_80 --output ./results/generated_audit_rf
```

Run the audit after the fresh score export. It writes new cross-market exclusions and detector metrics. The RF audit refits 500-tree, depth-30 forests on the same included split.

### Normalization comparison

For Table EC.8, the market-level graph archives are in `data/benchmark_20_80/`. Generate the global-level graph archives with the [Table EC.7 command](#global-normalization), then run the baseline and federated MLP sources on each graph set. The proposed detector's market-level scores come from the included corrected checkpoint; its global-level scores come from the fresh Table EC.7 run.

```bash
python ./src/baseline/Baseline_model_separate.py --dataset_path ./data/generated_global_min_max/ --detector-weights ./results/generated_table_ec7_global/model_weights.pth --detector-checkpoint auto --rf-output ./results/generated_ec8_global_baselines/rf_separate.csv
python ./src/baseline/federated_MLP.py --dataset_path ./data/benchmark_20_80/ --output-dir ./results/generated_ec8_market_fed_mlp
python ./src/baseline/federated_MLP.py --dataset_path ./data/generated_global_min_max/ --output-dir ./results/generated_ec8_global_fed_mlp
python ./src/main.py --dataset_path ./data/benchmark_20_80/ --save_model_path ./data/checkpoints/model_weights.pth --output-dir ./results/generated_ec8_market_detector
```

The first baseline command under [Baselines and audits](#baselines-and-audits) supplies the market-level LR and SVM results. The global detector command is already listed under [Global normalization](#global-normalization).

### Figure EC.7

The supplied seven-market values for all ten plotted methods are in `data/figure_ec7/baseline_fig_by_split.json`. The left group is labeled 20% training and the right group 10% training. The command redraws the figure from that JSON and validates every saved mean against its seven market values. It does not rerun the underlying models.

```bash
python ./src/plotting/plot_figure_ec7.py --input ./data/figure_ec7/baseline_fig_by_split.json --output ./results/generated_figure_ec7/baseline_comparison_by_split.png
```

### Intervention

The intervention policies, including the hierarchical policy without label propagation, run from the bundled `data/intervention/` NPZs and write one dated directory to `results/intervention_runs/`:

```bash
python ./src/intervention_module/run_all_interventions.py
```

This runs three unbudgeted policies and two budgeted variants, so there are five policy outputs. The saved CSVs and logs are in `results/intervention_reference/`. The saved aggregate CSV contains manually inserted panel headings; use the per-policy CSVs for machine reading. The 500-episode RL commands can take a long time.

### Full data

```bash
python ./src/full_scale/large_scale_main.py --dataset ./data/full_graphs --weights ./data/checkpoints/large_scale_model_weights.pth
python ./src/table_ec33/gnn_focal_only.py --dataset ./data/full_graphs --output-dir ./results/generated_ec33_gnn_focal
```

The first command evaluates the included full-scale detector checkpoint. The second trains a fresh GNN plus focal-loss comparator on the same saved full-data splits. Its separate source and configuration are documented in `src/table_ec33/README.md`; its CSV, fitted checkpoint and provenance manifest are written to `results/generated_ec33_gnn_focal/`.

The included model commands were checked statically and with available self-tests. Full model execution requires PyTorch Geometric, which is unavailable in the preparation environment.
