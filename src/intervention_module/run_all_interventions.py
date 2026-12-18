"""Run the intervention experiments and combine their market-level results.

Run from any directory with: python intervention_module/run_all_interventions.py
Each script executes unchanged in an isolated working directory. The scripts read
the project's saved intervention NPZ predictions through links; this runner does
not recompute detector predictions.
"""

import argparse
import ast
import csv
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


MODULE = Path(__file__).resolve().parent
PROJECT = MODULE.parent.parent
INTERVENTION_DATASET = PROJECT / "data" / "intervention"
RAW_DATASET = INTERVENTION_DATASET
LP_DATASET = INTERVENTION_DATASET
MARKETS = (
    "US bank", "Germany Bank", "France Bank", "Italy Bank",
    "Spain Bank", "China Bank", "Rest_countries",
)
POLICIES = {
    "fixed_threshold": (
        "fixed_threshold_intervention.py",
        "baseline_fixed_threshold_results.csv",
        None,
        "data_for_intervention.npz",
    ),
    "hierarchical_rl_without_lp": (
        "hierarchical_rl_intervention.py",
        "intervention_results.csv",
        "type_I_II_results.csv",
        "data_for_intervention.npz",
    ),
    "hierarchical_rl": (
        "hierarchical_rl_intervention.py",
        "intervention_results.csv",
        "type_I_II_results.csv",
        "data_for_intervention_with_LP.npz",
    ),

    "fixed_threshold_budget": (
        "fixed_threshold_intervention_fixed_budget.py",
        "baseline_fixed_threshold_results.csv",
        None,
        "data_for_intervention_with_LP.npz",
    ),

    "hierarchical_rl_budget": (
        "hierarchical_rl_intervention_fixed_budget.py",
        "intervention_fixed_budget_results.csv",
        "type_I_II_results.csv",
        "data_for_intervention_with_LP.npz",
    ),
}
FIELDS = (
    "policy", "market", "input_variant", "input_file", "source_script", "script_sha256",
    "threshold", "baseline_threshold", "budget_ratio", "num_interventions",
    "total_loss", "prevented_loss", "remaining_loss", "prevented_share",
    "type_i_error", "type_ii_error", "error_scope",
    "type_i_before_budget", "type_ii_before_budget",
    "tp", "fp", "fn", "tn",
)


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        result = list(csv.DictReader(stream))
    if len(result) != len(MARKETS):
        raise ValueError(f"Expected seven market rows in {path}; got {len(result)}")
    names = [row.get("graph_name") for row in result]
    if set(names) != set(MARKETS) or len(set(names)) != len(MARKETS):
        raise ValueError(f"Unexpected or duplicate markets in {path}: {names}")
    return {row["graph_name"]: row for row in result}


def default_argument(path, function, argument):
    """Read a script's literal Python default without importing or running it."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == function)
    positional = node.args.posonlyargs + node.args.args
    names = [a.arg for a in positional]
    defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
    defaults.update({a.arg: value for a, value in
                     zip(node.args.kwonlyargs, node.args.kw_defaults) if value is not None})
    return ast.literal_eval(defaults[argument])


def link_inputs(workspace, suffix, dataset_dir, target_suffix=None):
    """Make ../dataset resolve without copying large NPZ files."""
    dataset_link = workspace / "dataset"
    dataset_link.mkdir()
    for market in MARKETS:
        source = dataset_dir / f"{market}_{suffix}"
        target = dataset_link / f"{market}_{target_suffix or suffix}"
        try:
            os.link(source, target)
        except OSError:
            try:
                target.symlink_to(source)
            except OSError as exc:
                raise RuntimeError(f"Could not link {source}: {exc}") from exc
    work = workspace / "work"
    work.mkdir()
    return work


def normalize(policy, raw_dir, dataset_dir):
    script_name, loss_name, error_name, suffix = POLICIES[policy]
    script = MODULE / script_name
    losses = rows(raw_dir / loss_name)
    errors = rows(raw_dir / error_name) if error_name else None
    output = []
    for market in MARKETS:
        loss = losses[market]
        error = errors[market] if errors else loss
        total = float(loss["Total_loss"])
        loss_key = ("intervention_loss_fixed_budget"
                    if policy == "fixed_threshold_budget" else "intervention_loss")
        prevented = float(loss[loss_key])
        remaining = float(loss["failure_loss"])
        if not math.isclose(total, prevented + remaining, rel_tol=1e-10, abs_tol=0.01):
            raise ValueError(f"Loss does not reconcile: {policy}/{market}")
        if policy == "fixed_threshold_budget":
            budget_ratio = float(loss["budget_ratio"])
            threshold = loss["fixed_budget_threshold"]
            baseline_threshold = loss["baseline_threshold"]
        elif policy == "hierarchical_rl_budget":
            budget_ratio = default_argument(script, "train_hierarchical_fixed_budget",
                                            "fixed_budget_ratio")
            threshold = loss["threshold"]
            baseline_threshold = ""
        else:
            budget_ratio = ""
            threshold = loss["threshold"]
            baseline_threshold = ""
        before_budget = policy == "hierarchical_rl_budget"
        output.append({
            "policy": policy,
            "market": market,
            "input_variant": ("without_LP" if policy in
                              ("fixed_threshold", "hierarchical_rl_without_lp") else "with_LP"),
            "input_file": str(dataset_dir / f"{market}_{suffix}"),
            "source_script": script_name,
            "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "threshold": threshold,
            "baseline_threshold": baseline_threshold,
            "budget_ratio": budget_ratio,
            "num_interventions": loss.get("num_interventions", ""),
            "total_loss": total,
            "prevented_loss": prevented,
            "remaining_loss": remaining,
            "prevented_share": prevented / total if total else "",
            "type_i_error": "" if before_budget else error["Type_I_error(FPR)"],
            "type_ii_error": "" if before_budget else error["Type_II_error(FNR)"],
            "error_scope": "pre_budget_only" if before_budget else "actual_interventions",
            "type_i_before_budget": error["Type_I_error(FPR)"] if before_budget else "",
            "type_ii_before_budget": error["Type_II_error(FNR)"] if before_budget else "",
            "tp": "" if before_budget else error.get("TP", ""),
            "fp": "" if before_budget else error.get("FP", ""),
            "fn": "" if before_budget else error.get("FN", ""),
            "tn": "" if before_budget else error.get("TN", ""),
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data-dir", type=Path, default=RAW_DATASET,
                        help="Directory containing *_data_for_intervention.npz")
    parser.add_argument("--lp-data-dir", type=Path, default=LP_DATASET,
                        help="Directory containing *_data_for_intervention_with_LP.npz")
    parser.add_argument("--output-dir", type=Path,
                        help="New run directory; defaults to results/intervention_runs/<UTC time>")
    parser.add_argument("--only", nargs="+", choices=POLICIES, default=list(POLICIES),
                        help="Optional subset of policies")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check scripts and input files without running experiments")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.only))
    raw_data_dir = args.raw_data_dir.resolve()
    lp_data_dir = args.lp_data_dir.resolve()
    for policy in selected:
        script_name, _, _, suffix = POLICIES[policy]
        dataset_dir = (raw_data_dir if policy in
                       ("fixed_threshold", "hierarchical_rl_without_lp") else lp_data_dir)
        if not (MODULE / script_name).is_file():
            parser.error(f"Missing script: {MODULE / script_name}")
        for market in MARKETS:
            source = dataset_dir / f"{market}_{suffix}"
            if not source.is_file():
                parser.error(f"Missing intervention input: {source}")
        print(f"{policy}: {script_name} ({suffix})", flush=True)
    if (any(policy in selected for policy in ("fixed_threshold", "hierarchical_rl_without_lp"))
            and any(policy in selected for policy in
                    ("fixed_threshold_budget", "hierarchical_rl", "hierarchical_rl_budget"))):
        import numpy as np
        for market in MARKETS:
            raw = raw_data_dir / f"{market}_data_for_intervention.npz"
            lp = lp_data_dir / f"{market}_data_for_intervention_with_LP.npz"
            with np.load(raw, allow_pickle=True) as left, np.load(lp, allow_pickle=True) as right:
                if not all(np.array_equal(left[key], right[key]) for key in
                           ("edge_idx", "label", "train_idx", "test_idx", "amount")):
                    parser.error(f"Raw and LP inputs do not share rows and splits: {market}")
    if args.dry_run:
        print("Input check passed. No experiment was run.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = (args.output_dir or PROJECT / "results" / "intervention_runs" / stamp).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    combined = []
    for policy in selected:
        script_name, loss_name, error_name, suffix = POLICIES[policy]
        dataset_dir = (raw_data_dir if policy in
                       ("fixed_threshold", "hierarchical_rl_without_lp") else lp_data_dir)
        raw_dir = destination / policy
        raw_dir.mkdir()
        with tempfile.TemporaryDirectory(prefix=".intervention_", dir=PROJECT) as temp:
            target_suffix = ("data_for_intervention_with_LP.npz"
                             if policy == "hierarchical_rl_without_lp" else None)
            work = link_inputs(Path(temp), suffix, dataset_dir, target_suffix)
            log_path = raw_dir / "run.log"
            print(f"Running {policy}; log: {log_path}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run([sys.executable, str(MODULE / script_name)],
                                        cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                        check=False)
            if result.returncode:
                raise RuntimeError(f"{policy} failed (exit {result.returncode}); see {log_path}")
            for filename in (loss_name, error_name):
                if filename:
                    source = work / filename
                    if not source.is_file():
                        raise RuntimeError(f"{policy} did not write {filename}; see {log_path}")
                    shutil.copy2(source, raw_dir / filename)
        combined.extend(normalize(policy, raw_dir, dataset_dir))

    result_path = destination / "intervention_results_aggregated.csv"
    with result_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(combined)
    print(f"Saved {len(combined)} market-policy rows: {result_path}")


if __name__ == "__main__":
    main()
