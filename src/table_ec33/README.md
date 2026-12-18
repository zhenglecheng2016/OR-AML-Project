# Table EC.33: GNN with focal loss

Run from the `new_demo` directory:

```bash
python ./src/table_ec33/gnn_focal_only.py --dataset ./data/full_graphs --output-dir ./results/generated_ec33_gnn_focal
```

This comparator uses the same seven full-data graph archives and saved train/test indices as the proposed detector. Its model contains only the propagated-feature graph encoder and edge decoder; it trains with focal loss alone. It does not load a detector checkpoint or a saved feature cache. The CSV, fitted checkpoint, and graph/checkpoint hashes are written to the output directory. Defaults follow the full-data code: 2,000 federated rounds, 16 local epochs, focal alpha 0.9, gamma 4.0, and seed 42. The graph loader requires a CUDA GPU.
