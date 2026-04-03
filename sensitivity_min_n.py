#!/usr/bin/env python3
"""
sensitivity_min_n.py — Minimum-n threshold sensitivity analysis
================================================================
Runs the full permutation test at min-n = 20, 30, 50 and produces
a comparison table (Supplementary Table S2).

Usage:
  python sensitivity_min_n.py F_PROACT_ALSFRS.csv F_PROACT_TREATMENT.csv

Options:
  --n-perms N     Number of permutations (default: 1000)
  --output DIR    Output directory (default: sensitivity_results/)
  --seed N        Random seed (default: 42)

Requires: entropy_arm_divergence.py in the same directory.

Author: Anderson M. Rodriguez (amr28693@uga.edu)
"""

import sys
import os
import json
import time
import argparse
import numpy as np
import pandas as pd

# Import core functions from main script
from entropy_arm_divergence import (
    load_data, classify_arm, compute_entropy_by_arm,
    compute_divergence, run_permutation_test
)

THRESHOLDS = [20, 30, 50]


def main():
    parser = argparse.ArgumentParser(
        description="Sensitivity analysis: min-n threshold robustness")
    parser.add_argument("alsfrs_csv", help="Path to F_PROACT_ALSFRS.csv")
    parser.add_argument("arms_csv", help="Path to F_PROACT_TREATMENT.csv")
    parser.add_argument("--n-perms", type=int, default=1000)
    parser.add_argument("--output", default="sensitivity_results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    t_start = time.time()

    print("=" * 70)
    print("SENSITIVITY ANALYSIS: MINIMUM-N THRESHOLD")
    print(f"  Thresholds: {THRESHOLDS}")
    print(f"  Permutations: {args.n_perms}")
    print("=" * 70)

    # Load data once
    df, item_cols = load_data(args.alsfrs_csv, args.arms_csv)

    arm_classes = {a: classify_arm(a) for a in df["Arm"].unique()}
    drug_arms = [a for a, c in arm_classes.items() if c == "drug"]
    plac_arms = [a for a, c in arm_classes.items() if c == "placebo"]

    if not drug_arms or not plac_arms:
        print(f"  ERROR: Need at least one drug and one placebo arm.")
        print(f"  Detected: {arm_classes}")
        sys.exit(1)

    drug_arm = drug_arms[0]
    plac_arm = plac_arms[0]

    # Run permutation test at each threshold
    all_results = {}
    for min_n in THRESHOLDS:
        print(f"\n{'=' * 70}")
        print(f"  THRESHOLD: min-n = {min_n}")
        print(f"{'=' * 70}")

        results, obs, traj, months, domains, info = run_permutation_test(
            df, item_cols, drug_arm, plac_arm, args.n_perms, min_n, args.seed)

        all_results[min_n] = {
            "results": results,
            "obs": obs,
            "months": months,
            "n_months": len(months),
        }

        # Save individual results
        results_clean = {}
        for k, v in results.items():
            results_clean[k] = {kk: vv for kk, vv in v.items()
                                if kk != "null_values"}
        outpath = os.path.join(args.output, f"permtest_min_n_{min_n}.json")
        with open(outpath, "w") as f:
            json.dump(results_clean, f, indent=2, default=float)
        print(f"  Saved: {outpath}")

    # Build comparison table
    print(f"\n{'=' * 70}")
    print("COMPARISON TABLE")
    print(f"{'=' * 70}")

    domains = ["Bulbar", "Fine_Motor", "Gross_Motor", "Respiratory"]
    rows = []

    header = (f"{'Metric':<30} " +
              "  ".join(f"{'min-n='+str(t):>14}" for t in THRESHOLDS))
    print(f"\n{header}")
    print("-" * len(header))

    # Per-domain IAD and p-values
    for d in domains:
        key = f"{d}_IAD"
        vals_iad = []
        vals_p = []
        for t in THRESHOLDS:
            r = all_results[t]["results"].get(key, {})
            vals_iad.append(r.get("observed", np.nan))
            vals_p.append(r.get("p_value", np.nan))

        line_iad = (f"{d + ' IAD':<30} " +
                    "  ".join(f"{v:>14.3f}" for v in vals_iad))
        line_p = (f"{d + ' p-value':<30} " +
                  "  ".join(f"{v:>14.4f}" for v in vals_p))
        print(line_iad)
        print(line_p)

        rows.append({"Metric": f"{d} IAD",
                      **{f"min_n_{t}": f"{vals_iad[i]:.4f}"
                         for i, t in enumerate(THRESHOLDS)}})
        rows.append({"Metric": f"{d} p-value",
                      **{f"min_n_{t}": f"{vals_p[i]:.4f}"
                         for i, t in enumerate(THRESHOLDS)}})
        print()

    # Total IAD
    vals_iad = []
    vals_p = []
    for t in THRESHOLDS:
        r = all_results[t]["results"].get("total_IAD", {})
        vals_iad.append(r.get("observed", np.nan))
        vals_p.append(r.get("p_value", np.nan))

    line_iad = (f"{'Total IAD':<30} " +
                "  ".join(f"{v:>14.3f}" for v in vals_iad))
    line_p = (f"{'Total p-value':<30} " +
              "  ".join(f"{v:>14.4f}" for v in vals_p))
    print(line_iad)
    print(line_p)

    rows.append({"Metric": "Total IAD",
                  **{f"min_n_{t}": f"{vals_iad[i]:.4f}"
                     for i, t in enumerate(THRESHOLDS)}})
    rows.append({"Metric": "Total p-value",
                  **{f"min_n_{t}": f"{vals_p[i]:.4f}"
                     for i, t in enumerate(THRESHOLDS)}})

    # Sigma from null
    vals_sigma = []
    for t in THRESHOLDS:
        r = all_results[t]["results"].get("total_IAD", {})
        if r.get("null_std", 0) > 0:
            vals_sigma.append(
                (r["observed"] - r["null_mean"]) / r["null_std"])
        else:
            vals_sigma.append(np.nan)

    print()
    line_sig = (f"{'Total σ from null':<30} " +
                "  ".join(f"{v:>14.1f}" for v in vals_sigma))
    print(line_sig)

    rows.append({"Metric": "Total sigma from null",
                  **{f"min_n_{t}": f"{vals_sigma[i]:.1f}"
                     for i, t in enumerate(THRESHOLDS)}})

    # Fine Motor peak timing
    print()
    for arm_label, key_suffix in [("drug", "peak_drug"),
                                   ("plac", "peak_plac")]:
        key = f"Fine_Motor_{key_suffix}"
        vals = []
        for t in THRESHOLDS:
            vals.append(all_results[t]["obs"].get(key, np.nan))
        line = (f"{'FM peak ' + arm_label:<30} " +
                "  ".join(f"{v:>14.0f}" for v in vals))
        print(line)
        rows.append({"Metric": f"Fine Motor peak {arm_label}",
                      **{f"min_n_{t}": f"{vals[i]:.0f}"
                         for i, t in enumerate(THRESHOLDS)}})

    vals_diff = []
    for t in THRESHOLDS:
        vals_diff.append(all_results[t]["obs"].get(
            "Fine_Motor_peak_diff", np.nan))
    line = (f"{'FM peak difference':<30} " +
            "  ".join(f"{v:>14.0f}" for v in vals_diff))
    print(line)
    rows.append({"Metric": "Fine Motor peak difference",
                  **{f"min_n_{t}": f"{vals_diff[i]:.0f}"
                     for i, t in enumerate(THRESHOLDS)}})

    # Number of valid months
    print()
    vals_m = [all_results[t]["n_months"] for t in THRESHOLDS]
    line = (f"{'Valid months':<30} " +
            "  ".join(f"{v:>14d}" for v in vals_m))
    print(line)
    rows.append({"Metric": "Valid months",
                  **{f"min_n_{t}": str(vals_m[i])
                     for i, t in enumerate(THRESHOLDS)}})

    # Save CSV
    table_df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output, "table_s2_sensitivity.csv")
    table_df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"COMPLETE. Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
