"""Check the reviewer PPR and local2k outputs without repeating the full diffusion."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CORRECTED = "0c84c5812df2302f9061ca870ca01c6a8f69973b1be626c497f6345d4c7061ef"


def verify(root):
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    args = meta["arguments"]
    if meta["status"] != "complete" or args["expected_checkpoint"] != CORRECTED:
        raise ValueError("Run is incomplete or does not require the corrected checkpoint")
    seeds = pd.read_csv(root / "seed_subsets.csv")
    local2k_ks = set(args["local2k_ks"])
    pooling = seeds[(seeds.experiment == "pooling") & seeds.k.isin(local2k_ks)]
    if pooling.empty and not meta.get("smoke_test"):
        raise ValueError("No local2k pooling groups in the full run")
    checked = 0
    for (_, _, k, _), cell in pooling.groupby(["market", "group", "k", "subset"]):
        arms = {row.condition: row for row in cell.itertuples(index=False)}
        if set(arms) != {"local", "pooled", "local2k"}:
            raise ValueError("Incomplete three-arm pooling cell")
        excluded = [set(json.loads(row.excluded)) for row in arms.values()]
        if any(x != excluded[0] for x in excluded) or len(excluded[0]) != 3*k:
            raise ValueError("Pooling arms do not share exactly 3k exclusions")
        local = set(json.loads(arms["local"].seeds))
        foreign_arm = set(json.loads(arms["pooled"].seeds))
        extra_local_arm = set(json.loads(arms["local2k"].seeds))
        if not (len(local) == k and len(foreign_arm) == 2*k and len(extra_local_arm) == 2*k
                and local <= foreign_arm and local <= extra_local_arm
                and foreign_arm | extra_local_arm == excluded[0]):
            raise ValueError("Pooling seed composition or union is incorrect")
        checked += 1
    checks = pd.read_csv(root / "convergence_checks.csv")
    if checks.empty or not np.isfinite(checks.max_l1_residual).all() or checks.max_l1_residual.max() > 1e-9:
        raise ValueError("PPR convergence check failed")
    expected_cells = {(float(lam), float(alpha)) for lam in args["lambdas"] for alpha in args["alphas"]}
    for _, cell in checks.groupby("market"):
        if set(zip(cell["lambda"], cell.alpha)) != expected_cells:
            raise ValueError("Missing lambda/alpha operator cell")
    summary = pd.read_csv(root / "summary.csv")
    if not {"ppr", "ppr_both", "tracing_both", "evidence", "fusion"} <= set(summary.method):
        raise ValueError("Missing PPR or comparator summary rows")
    for filename in ("ppr_variant_paired_differences.csv", "pooling_local2k_paired_differences.csv"):
        paired = pd.read_csv(root / filename)
        if paired.empty and not meta.get("smoke_test"):
            raise ValueError(f"No contrasts in {filename}")
        if not paired.empty and (not np.allclose(paired.difference, paired.right_mean-paired.left_mean, atol=1e-12)
                                 or (paired.ci_low > paired.ci_high).any()):
            raise ValueError(f"Invalid paired-interval orientation in {filename}")
    print(f"Verified {checked} three-arm seed cells and {len(checks)} operator cells in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    verify(parser.parse_args().results)
