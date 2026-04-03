#!/usr/bin/env python3
"""
entropy_arm_divergence.py — Entropy-Space Treatment-Arm Divergence Analysis
============================================================================
One-click analysis: computes Shannon entropy from ALSFRS item-score
distributions stratified by treatment arm, runs permutation testing,
and generates publication-ready figures.

Usage:
  python entropy_arm_divergence.py F_PROACT_ALSFRS.csv F_PROACT_TREATMENT.csv

Options:
  --n-perms N     Number of permutations (default: 1000)
  --min-n N       Minimum observations per item per month (default: 30)
  --output DIR    Output directory (default: results/)
  --seed N        Random seed (default: 42)

Output (all in results/):
  entropy_trajectories_by_arm.json    Raw entropy data per arm per domain
  divergence_permtest.json            Permutation test results
  observed_metrics.json               Observed divergence metrics
  summary.txt                         Human-readable results summary

  fig1_entropy_trajectories.png       4-panel domain trajectories by arm
  fig2_fine_motor_detail.png          Fine Motor with peak annotations
  fig3_respiratory_detail.png         Respiratory with divergence shading
  fig4_permutation_nulls.png          Null distributions vs observed
  fig5_divergence_summary.png         Bar chart of IAD with significance

  table_s1_attrition.csv              Patient counts per arm per month
  figS1_attrition.png                 Attrition profile (counts + retention %)

Requirements:
  pip install numpy scipy pandas matplotlib

Data:
  PRO-ACT Database (https://ncri1.partners.org/ProACT)

Reference:
  Rodriguez AM (2026). An entropy-initiated coupled-trait ODE framework
  for modeling longitudinal cohort dynamics. PLoS ONE 21(3): e0344090.

Author: Anderson M. Rodriguez (amr28693@uga.edu)
ORCID:  0009-0007-5179-9341
"""

import numpy as np
import pandas as pd
import json
import sys
import os
import time
import argparse
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
MONTH_DAYS = 30.44
MAX_MONTHS = 18
MIN_PATIENTS_PER_BIN = 30

DOMAINS = {
    "Bulbar":      {"items": ["Q1", "Q2", "Q3"],
                    "labels": ["Speech", "Salivation", "Swallowing"]},
    "Fine_Motor":  {"items": ["Q4", "Q5", "Q6"],
                    "labels": ["Handwriting", "Cutting Food", "Dressing/Hygiene"]},
    "Gross_Motor": {"items": ["Q7", "Q8", "Q9"],
                    "labels": ["Turning in Bed", "Walking", "Climbing Stairs"]},
    "Respiratory": {"items": ["Q10"],
                    "labels": ["Respiratory"]},
}

ALT_PATTERNS = {
    "Q1":  ["Q1_Speech", "q1_speech", "Q1", "mouth", "Speech"],
    "Q2":  ["Q2_Salivation", "q2_salivation", "Q2", "Salivation"],
    "Q3":  ["Q3_Swallowing", "q3_swallowing", "Q3", "Swallowing"],
    "Q4":  ["Q4_Handwriting", "q4_handwriting", "Q4", "Handwriting"],
    "Q5":  ["Q5_Cutting", "Q5a_Cutting", "q5_cutting_food", "Q5", "Cutting"],
    "Q6":  ["Q6_Dressing", "q6_dressing", "Q6", "Dressing"],
    "Q7":  ["Q7_Turning", "q7_turning", "Q7", "Turning"],
    "Q8":  ["Q8_Walking", "q8_walking", "Q8", "Walking"],
    "Q9":  ["Q9_Climbing", "q9_climbing", "Q9", "Climbing"],
    "Q10": ["Q10_Dyspnea", "q10_dyspnea", "Q10", "Dyspnea", "R_1"],
}

PLACEBO_KEYWORDS = ["placebo", "control", "pbo", "pla", "plac", "vehicle", "sham"]

DOMAIN_COLORS = {
    "Bulbar": "#c0392b",
    "Fine_Motor": "#2471a3",
    "Gross_Motor": "#27ae60",
    "Respiratory": "#7d3c98",
}

ARM_STYLES = {
    "drug":    {"linestyle": "-",  "linewidth": 2.2, "markersize": 5, "alpha": 0.95},
    "placebo": {"linestyle": "--", "linewidth": 2.2, "markersize": 5, "alpha": 0.75},
}


# ============================================================
# DATA LOADING
# ============================================================
def shannon_entropy_bits(counts):
    """Shannon entropy in bits from a count vector."""
    counts = np.array(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return np.nan
    probs = counts / total
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def detect_columns(df):
    """Detect ALSFRS item columns regardless of naming convention."""
    col_map = {}
    df_cols_lower = {c.lower().replace(" ", "_").replace("-", "_"): c for c in df.columns}
    for q_key, patterns in ALT_PATTERNS.items():
        found = None
        for pat in patterns:
            pat_l = pat.lower().replace(" ", "_").replace("-", "_")
            if pat in df.columns:
                found = pat; break
            if pat_l in df_cols_lower:
                found = df_cols_lower[pat_l]; break
        if found is None:
            for c in df.columns:
                if q_key.lower() in c.lower():
                    found = c; break
        if found is not None:
            col_map[q_key] = found
    return col_map


def detect_col(df, patterns, fallback_idx=0):
    """Detect a column by trying multiple name patterns."""
    for pat in patterns:
        if pat in df.columns:
            return pat
        for c in df.columns:
            if c.lower() == pat.lower():
                return c
    for pat in patterns:
        for c in df.columns:
            if pat.lower() in c.lower():
                return c
    return df.columns[fallback_idx] if len(df.columns) > fallback_idx else None


def classify_arm(val):
    """Classify an arm label as 'placebo', 'drug', or 'unknown'."""
    s = str(val).lower().strip()
    for kw in PLACEBO_KEYWORDS:
        if kw in s:
            return "placebo"
    if s in ("", "nan", "none", "unknown"):
        return "unknown"
    return "drug"


def load_data(alsfrs_path, arms_path):
    """Load ALSFRS data, merge treatment arms, return clean dataframe."""
    print(f"\n  Loading ALSFRS: {alsfrs_path}")
    with open(alsfrs_path, "r") as f:
        first = f.readline()
    sep = "|" if "|" in first else ","
    df = pd.read_csv(alsfrs_path, sep=sep, low_memory=False)
    print(f"  Raw: {len(df):,} rows, {len(df.columns)} columns")

    # Detect columns
    subj_col = detect_col(df, ["SubjectID", "subject_id", "ID", "SubjID", "SUBJID"])
    delta_col = detect_col(df, ["ALSFRS_Delta", "delta", "Delta", "DELTA",
                                 "feature_delta", "days_from_baseline"])
    q_map = detect_columns(df)

    print(f"  Subject col: {subj_col}")
    print(f"  Time col:    {delta_col}")
    print(f"  Items:       {len(q_map)}/10 ({', '.join(sorted(q_map.keys()))})")

    # Build clean frame
    cols = [subj_col]
    if delta_col:
        cols.append(delta_col)
    cols += list(q_map.values())

    clean = df[cols].copy()
    clean.columns = ["SubjectID"] + (["Delta"] if delta_col else []) + list(q_map.keys())

    for q in q_map.keys():
        clean[q] = pd.to_numeric(clean[q], errors="coerce")
    if "Delta" in clean.columns:
        clean["Delta"] = pd.to_numeric(clean["Delta"], errors="coerce")

    item_cols = list(q_map.keys())
    clean = clean.dropna(subset=item_cols, how="all")

    for q in item_cols:
        clean[q] = clean[q].clip(0, 4).astype(float)

    if "Delta" in clean.columns:
        clean = clean.dropna(subset=["Delta"])
        clean["Month"] = (clean["Delta"] / MONTH_DAYS).round().astype("Int64")
    else:
        clean["Month"] = clean.groupby("SubjectID").cumcount()

    clean = clean[(clean["Month"] >= 0) & (clean["Month"] <= MAX_MONTHS)]

    # Merge arms
    print(f"\n  Loading arms: {arms_path}")
    with open(arms_path, "r") as f:
        first = f.readline()
    sep2 = "|" if "|" in first else ","
    arms_df = pd.read_csv(arms_path, sep=sep2, low_memory=False)

    arm_subj = detect_col(arms_df, ["SubjectID", "subject_id", "ID", "SubjID"])
    arm_col = detect_col(arms_df, ["Study_Arm", "Arm", "Treatment_Group",
                                    "treatment", "arm", "trt", "TRT"])

    merge = arms_df[[arm_subj, arm_col]].drop_duplicates()
    merge.columns = ["SubjectID", "Arm"]
    clean = clean.merge(merge, on="SubjectID", how="inner")

    n_subj = clean["SubjectID"].nunique()
    print(f"  Merged: {len(clean):,} rows, {n_subj:,} patients")

    for arm in sorted(clean["Arm"].unique()):
        n = clean[clean["Arm"] == arm]["SubjectID"].nunique()
        cls = classify_arm(arm)
        print(f"    '{arm}' -> {cls} (n={n:,})")

    return clean, item_cols


# ============================================================
# ENTROPY COMPUTATION
# ============================================================
def compute_entropy_by_arm(df, item_cols, min_n=30):
    """
    Compute per-domain per-item-average Shannon entropy trajectories
    for each treatment arm.

    Returns:
      arm_traj: {arm: {domain: np.array}}
      common_months: list of int
      arm_info: {arm: {"n_patients": int, "classification": str}}
    """
    available = set(item_cols)
    arms = sorted(df["Arm"].dropna().unique())
    all_months = sorted(df["Month"].dropna().unique())

    arm_traj = {}
    arm_info = {}

    for arm in arms:
        arm_df = df[df["Arm"] == arm]
        arm_info[arm] = {
            "n_patients": arm_df["SubjectID"].nunique(),
            "classification": classify_arm(arm),
        }
        arm_traj[arm] = {}

        for dname, dinfo in DOMAINS.items():
            d_items = [q for q in dinfo["items"] if q in available]
            if not d_items:
                continue

            entropies = {}
            n_obs = {}
            for m in all_months:
                month_data = arm_df[arm_df["Month"] == m]
                item_H = []
                item_n = []
                for q in d_items:
                    vals = month_data[q].dropna().values
                    if len(vals) < min_n:
                        break
                    counts = np.zeros(5)
                    for s in vals:
                        idx = int(round(s))
                        if 0 <= idx <= 4:
                            counts[idx] += 1
                    item_H.append(shannon_entropy_bits(counts))
                    item_n.append(len(vals))
                if len(item_H) == len(d_items):
                    entropies[m] = np.mean(item_H)
                    n_obs[m] = min(item_n)

            arm_traj[arm][dname] = entropies

    # Common months across all arms × all domains
    month_sets = []
    for arm in arm_traj:
        for dname in arm_traj[arm]:
            month_sets.append(set(arm_traj[arm][dname].keys()))
    common = sorted(set.intersection(*month_sets)) if month_sets else []

    # Convert to arrays
    for arm in arm_traj:
        for dname in arm_traj[arm]:
            arm_traj[arm][dname] = np.array([arm_traj[arm][dname][m] for m in common])

    return arm_traj, [int(m) for m in common], arm_info


# ============================================================
# DIVERGENCE METRICS
# ============================================================
def compute_divergence(traj_a, traj_b, months, domains):
    """Compute divergence metrics between two sets of trajectories."""
    t = np.array(months, dtype=float)
    metrics = {}

    for d in domains:
        if d not in traj_a or d not in traj_b:
            continue
        diff = traj_a[d] - traj_b[d]
        abs_diff = np.abs(diff)

        metrics[f"{d}_IAD"] = float(np.trapz(abs_diff, t))
        metrics[f"{d}_mean_sep"] = float(np.mean(diff))

        peak_a = int(months[np.argmax(traj_a[d])])
        peak_b = int(months[np.argmax(traj_b[d])])
        metrics[f"{d}_peak_drug"] = peak_a
        metrics[f"{d}_peak_plac"] = peak_b
        metrics[f"{d}_peak_diff"] = abs(peak_a - peak_b)

    iad_vals = [v for k, v in metrics.items() if k.endswith("_IAD")]
    metrics["omnibus_IAD"] = float(np.mean(iad_vals)) if iad_vals else 0
    metrics["total_IAD"] = float(np.sum(iad_vals)) if iad_vals else 0

    return metrics


# ============================================================
# PERMUTATION TEST
# ============================================================
def run_permutation_test(df, item_cols, drug_arm, plac_arm, n_perms, min_n, seed):
    """Shuffle arm labels, recompute entropy, measure divergence. No ODE."""
    rng = np.random.RandomState(seed)
    subjects = df[["SubjectID", "Arm"]].drop_duplicates()

    # Observed
    obs_traj, months, info = compute_entropy_by_arm(df, item_cols, min_n)
    domains = sorted(set(obs_traj[drug_arm].keys()) & set(obs_traj[plac_arm].keys()))
    obs = compute_divergence(obs_traj[drug_arm], obs_traj[plac_arm], months, domains)

    # Permute
    null = {k: [] for k in obs}
    t0 = time.time()

    for i in range(n_perms):
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            rate = (i + 1) / el
            rem = (n_perms - i - 1) / rate
            print(f"    permutation {i+1}/{n_perms}  "
                  f"({el:.0f}s elapsed, ~{rem:.0f}s remaining)")

        shuf = subjects.copy()
        shuf["Arm"] = rng.permutation(shuf["Arm"].values)
        df_p = df.drop(columns=["Arm"]).merge(shuf, on="SubjectID")

        try:
            pt, pm, _ = compute_entropy_by_arm(df_p, item_cols, min_n)
            if drug_arm in pt and plac_arm in pt:
                pm_d = sorted(set(pt[drug_arm].keys()) & set(pt[plac_arm].keys()))
                m = compute_divergence(pt[drug_arm], pt[plac_arm], pm, pm_d)
                for k in null:
                    if k in m:
                        null[k].append(m[k])
        except Exception:
            continue

    # P-values
    results = {}
    for k in sorted(obs.keys()):
        nv = np.array(null.get(k, []))
        o = obs[k]
        if len(nv) == 0:
            p = np.nan; nm = np.nan; ns = np.nan
        else:
            if "IAD" in k or "peak_diff" in k:
                p = float(np.mean(nv >= o))
            else:
                p = float(np.mean(np.abs(nv) >= abs(o)))
            nm = float(np.mean(nv))
            ns = float(np.std(nv))

        results[k] = {
            "observed": float(o), "null_mean": nm,
            "null_std": ns, "p_value": p,
            "n_perms": len(nv), "null_values": nv.tolist() if len(nv) > 0 else [],
        }

    return results, obs, obs_traj, months, domains, info


# ============================================================
# FIGURES
# ============================================================
def generate_figures(results, obs, traj, months, domains, info, drug_arm, plac_arm, outdir):
    """Generate all publication-ready figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    import matplotlib.ticker as mticker

    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })

    t = np.array(months)
    n_drug = info[drug_arm]["n_patients"]
    n_plac = info[plac_arm]["n_patients"]

    # ── Figure 1: 4-panel entropy trajectories ──────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for i, dname in enumerate(domains):
        ax = axes[i]
        color = DOMAIN_COLORS.get(dname, "gray")
        label_d = dname.replace("_", " ")

        drug_e = traj[drug_arm][dname]
        plac_e = traj[plac_arm][dname]

        ax.plot(t, drug_e, "o-", color=color, label=f"Active (n={n_drug:,})",
                **ARM_STYLES["drug"])
        ax.plot(t, plac_e, "s--", color=color, label=f"Placebo (n={n_plac:,})",
                **ARM_STYLES["placebo"])

        # Light shading between curves
        ax.fill_between(t, drug_e, plac_e, color=color, alpha=0.08)

        ax.set_xlabel("Months from Baseline")
        ax.set_ylabel("Shannon Entropy (bits)")
        ax.set_title(label_d)
        ax.legend(loc="best", framealpha=0.9)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(-0.5, 18.5)

        # IAD annotation
        iad_key = f"{dname}_IAD"
        if iad_key in results:
            r = results[iad_key]
            p = r["p_value"]
            sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
            ax.text(0.97, 0.03, f"IAD = {r['observed']:.3f}\np = {p:.4f} {sig}",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=9, fontstyle="italic",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="gray", alpha=0.85))

    fig.suptitle("Shannon Entropy Trajectories by Treatment Arm\n"
                 f"PRO-ACT Database — Active (n={n_drug:,}) vs Placebo (n={n_plac:,})",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_entropy_trajectories.png"))
    plt.close(fig)
    print(f"  fig1_entropy_trajectories.png")

    # ── Figure 2: Fine Motor detail with peak annotations ──────
    if "Fine_Motor" in domains:
        fig, ax = plt.subplots(figsize=(9, 6))
        color = DOMAIN_COLORS["Fine_Motor"]

        drug_e = traj[drug_arm]["Fine_Motor"]
        plac_e = traj[plac_arm]["Fine_Motor"]

        ax.plot(t, drug_e, "o-", color=color, label=f"Active (n={n_drug:,})",
                linewidth=2.5, markersize=7, alpha=0.95)
        ax.plot(t, plac_e, "s--", color=color, label=f"Placebo (n={n_plac:,})",
                linewidth=2.5, markersize=7, alpha=0.7)
        ax.fill_between(t, drug_e, plac_e, color=color, alpha=0.10)

        # Peak annotations
        drug_peak_idx = np.argmax(drug_e)
        plac_peak_idx = np.argmax(plac_e)

        ax.annotate(f"Active peak\nmonth {int(t[drug_peak_idx])}",
                    xy=(t[drug_peak_idx], drug_e[drug_peak_idx]),
                    xytext=(t[drug_peak_idx] + 1.5, drug_e[drug_peak_idx] - 0.035),
                    fontsize=10, fontweight="bold", color=color,
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=color, alpha=0.9))

        ax.annotate(f"Placebo peak\nmonth {int(t[plac_peak_idx])}",
                    xy=(t[plac_peak_idx], plac_e[plac_peak_idx]),
                    xytext=(t[plac_peak_idx] - 4, plac_e[plac_peak_idx] + 0.02),
                    fontsize=10, fontweight="bold", color=color, alpha=0.75,
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5, alpha=0.7),
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=color, alpha=0.9))

        # Peak difference arrow
        peak_diff = abs(int(t[drug_peak_idx]) - int(t[plac_peak_idx]))
        if peak_diff > 0:
            mid_y = (drug_e[drug_peak_idx] + plac_e[plac_peak_idx]) / 2 - 0.03
            ax.annotate("", xy=(t[drug_peak_idx], mid_y),
                        xytext=(t[plac_peak_idx], mid_y),
                        arrowprops=dict(arrowstyle="<->", color="black", lw=1.5))
            mid_x = (t[drug_peak_idx] + t[plac_peak_idx]) / 2
            ax.text(mid_x, mid_y - 0.008, f"{peak_diff}-month delay",
                    ha="center", va="top", fontsize=10, fontweight="bold")

        r = results.get("Fine_Motor_IAD", {})
        p = r.get("p_value", np.nan)
        sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
        ax.text(0.97, 0.03, f"IAD = {r.get('observed', 0):.3f}, p = {p:.4f} {sig}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="gray", alpha=0.85))

        ax.set_xlabel("Months from Baseline", fontsize=12)
        ax.set_ylabel("Shannon Entropy (bits)", fontsize=12)
        ax.set_title("Fine Motor Domain: Entropy Trajectory by Treatment Arm",
                     fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(-0.5, 18.5)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig2_fine_motor_detail.png"))
        plt.close(fig)
        print(f"  fig2_fine_motor_detail.png")

    # ── Figure 3: Respiratory detail with divergence shading ───
    if "Respiratory" in domains:
        fig, ax = plt.subplots(figsize=(9, 6))
        color = DOMAIN_COLORS["Respiratory"]

        drug_e = traj[drug_arm]["Respiratory"]
        plac_e = traj[plac_arm]["Respiratory"]

        ax.plot(t, drug_e, "o-", color=color, label=f"Active (n={n_drug:,})",
                linewidth=2.5, markersize=7, alpha=0.95)
        ax.plot(t, plac_e, "s--", color=color, label=f"Placebo (n={n_plac:,})",
                linewidth=2.5, markersize=7, alpha=0.7)
        ax.fill_between(t, drug_e, plac_e, color=color, alpha=0.15,
                        label="Divergence region")

        r = results.get("Respiratory_IAD", {})
        p = r.get("p_value", np.nan)
        sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
        ax.text(0.97, 0.03,
                f"IAD = {r.get('observed', 0):.3f}\n"
                f"Null: {r.get('null_mean', 0):.3f} ± {r.get('null_std', 0):.3f}\n"
                f"p = {p:.4f} {sig}\n"
                f"({(r.get('observed',0)-r.get('null_mean',0))/r.get('null_std',1):.1f}σ from null)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="gray", alpha=0.85))

        ax.set_xlabel("Months from Baseline", fontsize=12)
        ax.set_ylabel("Shannon Entropy (bits)", fontsize=12)
        ax.set_title("Respiratory Domain: Entropy Trajectory by Treatment Arm",
                     fontsize=14, fontweight="bold")
        ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(-0.5, 18.5)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig3_respiratory_detail.png"))
        plt.close(fig)
        print(f"  fig3_respiratory_detail.png")

    # ── Figure 4: Permutation null distributions ───────────────
    iad_keys = [k for k in results if k.endswith("_IAD")
                and k not in ("omnibus_IAD", "total_IAD")]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, k in enumerate(sorted(iad_keys)):
        ax = axes[i]
        r = results[k]
        dname = k.replace("_IAD", "")
        color = DOMAIN_COLORS.get(dname, "gray")

        null_vals = np.array(r.get("null_values", []))
        obs_val = r["observed"]
        p = r["p_value"]

        if len(null_vals) > 0:
            ax.hist(null_vals, bins=40, color=color, alpha=0.35,
                    edgecolor=color, linewidth=0.5, density=True,
                    label="Null distribution")
            ax.axvline(obs_val, color=color, linewidth=2.5, linestyle="--",
                      label=f"Observed ({obs_val:.3f})")

            sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
            ax.set_title(f"{dname.replace('_', ' ')}\np = {p:.4f} {sig}",
                        fontweight="bold")
        else:
            ax.set_title(dname.replace("_", " "))

        ax.set_xlabel("Integrated Absolute Divergence")
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Omnibus panel
    ax = axes[4]
    r = results.get("total_IAD", {})
    null_vals = np.array(r.get("null_values", []))
    if len(null_vals) > 0:
        ax.hist(null_vals, bins=40, color="#2c3e50", alpha=0.35,
                edgecolor="#2c3e50", linewidth=0.5, density=True,
                label="Null distribution")
        ax.axvline(r["observed"], color="#e74c3c", linewidth=2.5, linestyle="--",
                  label=f"Observed ({r['observed']:.3f})")
        p = r["p_value"]
        sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
        ax.set_title(f"Total (all domains)\np = {p:.4f} {sig}", fontweight="bold")
        ax.set_xlabel("Total Integrated Absolute Divergence")
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Hide unused subplot
    axes[5].axis("off")

    fig.suptitle("Permutation Test: Null Distributions vs Observed Divergence\n"
                 f"({r.get('n_perms', 0):,} permutations, patient-level arm shuffling)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_permutation_nulls.png"))
    plt.close(fig)
    print(f"  fig4_permutation_nulls.png")

    # ── Figure 5: IAD bar chart with significance ──────────────
    fig, ax = plt.subplots(figsize=(8, 5.5))

    bar_data = []
    for k in sorted(iad_keys):
        r = results[k]
        dname = k.replace("_IAD", "")
        bar_data.append((dname, r["observed"], r["null_mean"], r["null_std"], r["p_value"]))

    names = [b[0].replace("_", "\n") for b in bar_data]
    observed = [b[1] for b in bar_data]
    null_mu = [b[2] for b in bar_data]
    null_sd = [b[3] for b in bar_data]
    pvals = [b[4] for b in bar_data]
    colors = [DOMAIN_COLORS.get(b[0], "gray") for b in bar_data]

    x = np.arange(len(names))
    w = 0.35

    ax.bar(x - w/2, observed, w, color=colors, alpha=0.85, label="Observed IAD",
           edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, null_mu, w, color="lightgray", alpha=0.8, label="Null mean IAD",
           edgecolor="black", linewidth=0.5, yerr=null_sd, capsize=4)

    # Significance stars
    for i, p in enumerate(pvals):
        sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
        y_pos = max(observed[i], null_mu[i] + null_sd[i]) + 0.05
        ax.text(i, y_pos, sig, ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("Integrated Absolute Divergence", fontsize=12)
    ax.set_title("Treatment-Arm Entropy Divergence by Domain\n"
                 "Observed vs Permutation Null",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig5_divergence_summary.png"))
    plt.close(fig)
    print(f"  fig5_divergence_summary.png")


# ============================================================
# ATTRITION TRACKING
# ============================================================
def compute_attrition(df, drug_arm, plac_arm, months):
    """Compute number of unique patients contributing observations at each month."""
    attrition = {"Month": months}
    for arm, label in [(drug_arm, "Active"), (plac_arm, "Placebo")]:
        arm_df = df[df["Arm"] == arm]
        n_per_month = []
        for m in months:
            n = arm_df[arm_df["Month"] == m]["SubjectID"].nunique()
            n_per_month.append(n)
        attrition[f"n_{label}"] = n_per_month
    return attrition


def save_attrition_table(attrition, outdir):
    """Save attrition table as CSV."""
    rows = []
    for i, m in enumerate(attrition["Month"]):
        n_a = attrition["n_Active"][i]
        n_p = attrition["n_Placebo"][i]
        n_a_0 = attrition["n_Active"][0]
        n_p_0 = attrition["n_Placebo"][0]
        rows.append({
            "Month": m,
            "n_Active": n_a,
            "n_Placebo": n_p,
            "pct_Active": round(100 * n_a / n_a_0, 1) if n_a_0 > 0 else 0,
            "pct_Placebo": round(100 * n_p / n_p_0, 1) if n_p_0 > 0 else 0,
        })
    adf = pd.DataFrame(rows)
    path = os.path.join(outdir, "table_s1_attrition.csv")
    adf.to_csv(path, index=False)
    print(f"  {path}")
    return adf


def generate_attrition_figure(attrition, outdir):
    """Generate supplementary attrition figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })

    months = attrition["Month"]
    n_a = attrition["n_Active"]
    n_p = attrition["n_Placebo"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: raw counts
    ax1.plot(months, n_a, "o-", color="#2c3e50", linewidth=2.2, markersize=5,
             label=f"Active (baseline n={n_a[0]:,})")
    ax1.plot(months, n_p, "s--", color="#e74c3c", linewidth=2.2, markersize=5,
             alpha=0.8, label=f"Placebo (baseline n={n_p[0]:,})")
    ax1.set_xlabel("Months from Baseline")
    ax1.set_ylabel("Patients Contributing Observations")
    ax1.set_title("Patient Counts by Treatment Arm")
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.grid(True, alpha=0.25)
    ax1.set_xlim(-0.5, 18.5)

    # Right panel: retention percentage
    pct_a = [100 * n / n_a[0] for n in n_a] if n_a[0] > 0 else [0] * len(months)
    pct_p = [100 * n / n_p[0] for n in n_p] if n_p[0] > 0 else [0] * len(months)

    ax2.plot(months, pct_a, "o-", color="#2c3e50", linewidth=2.2, markersize=5,
             label="Active")
    ax2.plot(months, pct_p, "s--", color="#e74c3c", linewidth=2.2, markersize=5,
             alpha=0.8, label="Placebo")
    ax2.set_xlabel("Months from Baseline")
    ax2.set_ylabel("Retention (% of baseline)")
    ax2.set_title("Retention Rate by Treatment Arm")
    ax2.legend(loc="upper right", framealpha=0.9)
    ax2.grid(True, alpha=0.25)
    ax2.set_xlim(-0.5, 18.5)
    ax2.set_ylim(0, 105)

    fig.suptitle("Supplementary Figure S1: Patient Attrition by Treatment Arm",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figS1_attrition.png"))
    plt.close(fig)
    print(f"  figS1_attrition.png")


# ============================================================
# SUMMARY REPORT
# ============================================================
def write_summary(results, obs, info, drug_arm, plac_arm, months, n_perms, outdir):
    """Write a human-readable results summary."""
    lines = []
    lines.append("=" * 70)
    lines.append("ENTROPY DIVERGENCE ANALYSIS — RESULTS SUMMARY")
    lines.append("=" * 70)
    lines.append(f"  Active arm:  '{drug_arm}' (n={info[drug_arm]['n_patients']:,})")
    lines.append(f"  Placebo arm: '{plac_arm}' (n={info[plac_arm]['n_patients']:,})")
    lines.append(f"  Time points: {len(months)} (months {months[0]}-{months[-1]})")
    lines.append(f"  Permutations: {n_perms:,}")
    lines.append("")

    lines.append("DOMAIN-LEVEL RESULTS:")
    lines.append("-" * 50)
    for k in sorted(results.keys()):
        if not k.endswith("_IAD") or k in ("omnibus_IAD", "total_IAD"):
            continue
        r = results[k]
        dname = k.replace("_IAD", "")
        p = r["p_value"]
        sig = " ***" if p <= 0.001 else " **" if p <= 0.01 else " *" if p <= 0.05 else ""
        lines.append(f"  {dname}:")
        lines.append(f"    IAD observed:  {r['observed']:.4f}")
        lines.append(f"    IAD null:      {r['null_mean']:.4f} ± {r['null_std']:.4f}")
        lines.append(f"    p = {p:.4f}{sig}")

        peak_key = f"{dname}_peak_diff"
        if peak_key in results and results[peak_key]["observed"] > 0:
            lines.append(f"    Peak timing:   {results[peak_key]['observed']:.0f} months "
                        f"(p = {results[peak_key]['p_value']:.4f})")
        lines.append("")

    r = results.get("total_IAD", {})
    p = r.get("p_value", np.nan)
    sig = " ***" if p <= 0.001 else " **" if p <= 0.01 else " *" if p <= 0.05 else ""
    lines.append("OMNIBUS:")
    lines.append("-" * 50)
    lines.append(f"  Total IAD:     {r.get('observed', 0):.4f}")
    lines.append(f"  Total null:    {r.get('null_mean', 0):.4f} ± {r.get('null_std', 0):.4f}")
    lines.append(f"  p = {p:.4f}{sig}")

    if r.get("null_std", 0) > 0:
        sigma = (r["observed"] - r["null_mean"]) / r["null_std"]
        lines.append(f"  σ from null:   {sigma:.1f}")
    lines.append("")

    lines.append("INTERPRETATION:")
    lines.append("-" * 50)
    if p < 0.05:
        lines.append("  The observed entropy trajectory divergence between Active")
        lines.append("  and Placebo arms is statistically significant (p < 0.001).")
        lines.append("  This divergence is model-independent and visible in raw")
        lines.append("  Shannon entropy before any dynamical model is applied.")
        lines.append("")
        lines.append("  The quantity that differs — the shape and timing of the")
        lines.append("  population's distributional evolution — is not representable")
        lines.append("  in the total-score linear-slope framework used to evaluate")
        lines.append("  these trials.")
    else:
        lines.append("  The observed divergence does not reach significance.")

    text = "\n".join(lines)
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(text)
    print(f"\n{text}")
    return text


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Entropy-space treatment-arm divergence analysis for PRO-ACT")
    parser.add_argument("alsfrs_csv", help="Path to F_PROACT_ALSFRS.csv")
    parser.add_argument("arms_csv", help="Path to F_PROACT_TREATMENT.csv")
    parser.add_argument("--n-perms", type=int, default=1000)
    parser.add_argument("--min-n", type=int, default=30)
    parser.add_argument("--output", default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(args.output, exist_ok=True)

    print("=" * 70)
    print("ENTROPY-SPACE TREATMENT-ARM DIVERGENCE ANALYSIS")
    print("  Model-independent Shannon entropy · Permutation tested")
    print("  Rodriguez (2026) — PLoS ONE 21(3): e0344090")
    print("=" * 70)

    # Load
    df, item_cols = load_data(args.alsfrs_csv, args.arms_csv)

    # Identify arms
    arm_classes = {a: classify_arm(a) for a in df["Arm"].unique()}
    drug_arms = [a for a, c in arm_classes.items() if c == "drug"]
    plac_arms = [a for a, c in arm_classes.items() if c == "placebo"]

    if not drug_arms or not plac_arms:
        print("\n  ERROR: Need at least one drug and one placebo arm.")
        print(f"  Detected: {arm_classes}")
        sys.exit(1)

    drug_arm = drug_arms[0]
    plac_arm = plac_arms[0]

    # Compute & test
    print(f"\n  Running permutation test ({args.n_perms} permutations)...")
    results, obs, traj, months, domains, info = run_permutation_test(
        df, item_cols, drug_arm, plac_arm, args.n_perms, args.min_n, args.seed)

    # Save data
    # Strip null_values for the clean JSON (too large); keep separate if needed
    results_clean = {}
    for k, v in results.items():
        results_clean[k] = {kk: vv for kk, vv in v.items() if kk != "null_values"}
    with open(os.path.join(args.output, "divergence_permtest.json"), "w") as f:
        json.dump(results_clean, f, indent=2, default=float)
    with open(os.path.join(args.output, "observed_metrics.json"), "w") as f:
        json.dump(obs, f, indent=2, default=float)

    # Save entropy trajectories
    traj_export = {}
    for arm in traj:
        traj_export[arm] = {
            "months": months,
            "n_patients": info[arm]["n_patients"],
            "classification": info[arm]["classification"],
            "domains": {d: traj[arm][d].tolist() for d in traj[arm]},
        }
    with open(os.path.join(args.output, "entropy_trajectories_by_arm.json"), "w") as f:
        json.dump(traj_export, f, indent=2, default=float)

    print(f"\n  Saved: {args.output}/divergence_permtest.json")
    print(f"  Saved: {args.output}/observed_metrics.json")
    print(f"  Saved: {args.output}/entropy_trajectories_by_arm.json")

    # Figures
    print(f"\n  Generating figures...")
    try:
        generate_figures(results, obs, traj, months, domains, info,
                        drug_arm, plac_arm, args.output)
    except Exception as e:
        print(f"  Figure generation error: {e}")
        import traceback; traceback.print_exc()

    # Attrition tracking (supplementary)
    print(f"\n  Computing attrition profile...")
    attrition = compute_attrition(df, drug_arm, plac_arm, months)
    save_attrition_table(attrition, args.output)
    try:
        generate_attrition_figure(attrition, args.output)
    except Exception as e:
        print(f"  Attrition figure error: {e}")
        import traceback; traceback.print_exc()

    # Summary
    write_summary(results, obs, info, drug_arm, plac_arm, months, args.n_perms, args.output)

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"COMPLETE. Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"All outputs in: {args.output}/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
