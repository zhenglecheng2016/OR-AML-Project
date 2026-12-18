# Reviewer group-recovery extensions

Run from the `Graph_AML` project root in the Python environment used for detector inference. The script loads the corrected `model_weights.pth` and each market graph directly, recomputes the three-hop features in memory, and derives fresh detector scores and seed masks. It does not read saved score, seed-mask, or preprocessing caches, and it does not train a model. The evaluator requires a new output directory.

```text
python ./Demo/group_recovery/evaluate_group_recovery.py --project . --weights ./model_weights.pth --patterns ./HI-Small_patterns.txt.txt --dataset "./dataset/medium scale dataset/large_dataset_no_distribution_shift_fixed_min_max" --accounts ./dataset/HI-Small_accounts.csv --partition-source "./data generation/graph_partition_without_distribution_shift_random_split_fixed_min_max.py" --seed-threshold 0.85 --label-weight 0.1 --output ./Demo/runs/group_recovery_reviewer_extensions --experiments known pooling deployed --ks 1 2 3 5 --lambdas 0 0.1 0.5 1 --alphas 0.1 0.3 0.5 0.8 --local2k-ks 1 2 3 --subsets 10 --bootstrap 2000 --seed 42 --score-mode federated
python ./Demo/group_recovery/verify_reviewer_extensions.py --results ./Demo/runs/group_recovery_reviewer_extensions
```

The same script now ranks `ppr` on the original directed graph and `ppr_both` on `W + W.T` with each self-loop counted once before outgoing-row normalization. Both use joint uniform restart, the same freshly inferred edge scores, seed sets, candidate sets, oracle budgets and paired group-bootstrap draws. `fusion` continues to combine detector evidence with **directed** `ppr` at the same restart probability.

For pooling at `k = 1, 2, 3`, `local`, `pooled`, and `local2k` share the same candidate set, excluding the union of all `3k` selected accounts. Eligibility requires at least `2k` registry-local members, `k` eligible foreign members, and `L = |g| - 3k >= 2`. Pooling at `k = 5` retains the earlier two-arm `2k` exclusion. Known-member and deployed-seed experiments retain their prior seeds and candidates. The extra local seeds use a separate random stream, preserving the historical seed draws in the other arms.

Key outputs:

- `trials.csv`, `group_means.csv`, `summary.csv`: all three experiments, both PPR variants, each restart probability and each mixing weight.
- `ppr_variant_paired_differences.csv`: PPR or PPR-both minus PPR, two-way one-hop, direct evidence, or fusion as applicable, with paired percentile intervals.
- `pooling_local2k_paired_differences.csv`: pooled minus local2k and local2k minus local, with paired intervals.
- `known_member_tracing_table.csv`, `pooling_tracing_table.csv`: the existing outgoing and two-way one-hop rows, now beside both PPR variants.
- `seed_subsets.csv`, `eligibility.csv`, `convergence_checks.csv`, `metadata.json`: seed identities, cohort criteria, PPR residuals and checkpoint/source provenance.

The full four-alpha run is several times larger than the historical run. To keep each run near the historical size, rerun the command separately with one `--alphas` value and a distinct `--output` path. The seed and bootstrap random streams are keyed independently of the output path, so the matched comparisons remain reproducible across those runs.

The direct-inference version passes 22 unit tests, including tests for fresh seed selection and in-memory feature propagation. A small end-to-end run also passed in the project's `torch-gpu` environment using the corrected checkpoint (one Rest Countries group, one alpha and lambda setting, 20 bootstrap draws). The full reviewer experiment has not been run.
