"""
deduplicate_clean_test.py
Remove within-test duplicates from the clean test subset.

After cross-split leakage removal, the clean test set may still contain
duplicate pairs where both copies landed in the test set (e.g., 
BraTS20_Training_309 and BraTS2021_01514 are the same scan).

These are NOT leakage (neither copy is in train), but counting the same
patient twice biases the reported metrics and inflates effective n.

This script:
  1. Loads the clean test case list
  2. Detects within-test duplicates via exact hash OR metric identity
  3. Keeps only one copy from each duplicate group
  4. Saves the final deduplicated clean test list
  5. Recomputes aggregate metrics on the deduplicated set

Usage:
    python deduplicate_clean_test.py

Requires:
    - clean_test_cases.json from reeval_clean_subset_v2.py
    - per_case_metrics.csv from reeval_clean_subset_v2.py
    - case_hashes.csv from check_leakage_v2.py (if available)
    - Ground truth and prediction files for verification

Outputs:
    /workspace/analysis/leakage_v2/
        within_test_duplicates.json     — detected duplicate groups
        clean_test_deduplicated.json    — final unique test cases
        metrics_final_deduplicated.csv  — metrics on deduplicated set
        deduplication_report.txt        — full report
"""
from __future__ import annotations
import sys
import json
import csv
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

# ─── CONFIG ────────────────────────────────────────────────────────────
OUTPUT_DIR = "/workspace/analysis/leakage_v2"
CLEAN_CASES_JSON = f"{OUTPUT_DIR}/clean_test_cases.json"
PER_CASE_CSV = f"{OUTPUT_DIR}/per_case_metrics.csv"
CASE_HASHES_CSV = f"{OUTPUT_DIR}/case_hashes.csv"

# For metric-based duplicate detection
# Two cases are considered duplicates if ALL these metrics match exactly
FINGERPRINT_METRICS = [
    "Whole Tumor (WT)_dice",
    "Whole Tumor (WT)_hd95",
    "Tumor Core (TC)_dice",
    "Tumor Core (TC)_hd95",
    "Enhancing Tumor (ET)_dice",
    "Enhancing Tumor (ET)_hd95",
    "tumor_volume_voxels",
]

# Tolerance for floating point comparison
METRIC_TOLERANCE = 1e-6

# Label groups for aggregate metrics
LABEL_GROUPS = {
    "Whole Tumor (WT)": ["Whole Tumor (WT)_dice", "Whole Tumor (WT)_hd95",
                         "Whole Tumor (WT)_sensitivity", "Whole Tumor (WT)_specificity"],
    "Tumor Core (TC)": ["Tumor Core (TC)_dice", "Tumor Core (TC)_hd95",
                        "Tumor Core (TC)_sensitivity", "Tumor Core (TC)_specificity"],
    "Enhancing Tumor (ET)": ["Enhancing Tumor (ET)_dice", "Enhancing Tumor (ET)_hd95",
                             "Enhancing Tumor (ET)_sensitivity", "Enhancing Tumor (ET)_specificity"],
    "NCR": ["NCR_dice", "NCR_hd95", "NCR_sensitivity", "NCR_specificity"],
    "Edema": ["Edema_dice", "Edema_hd95", "Edema_sensitivity", "Edema_specificity"],
}
# ───────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ════════════════════════════════════════════════════════════════════════
# METHOD 1: HASH-BASED DUPLICATE DETECTION
# ════════════════════════════════════════════════════════════════════════

def find_hash_duplicates(clean_cases: list) -> list[list[str]]:
    """
    Use pre-computed case hashes to find within-test duplicates.
    Returns list of duplicate groups (each group is a list of case names).
    """
    hash_csv = Path(CASE_HASHES_CSV)
    if not hash_csv.exists():
        log("  ⚠ case_hashes.csv not found — skipping hash-based detection")
        return []

    # Load hashes
    case_hash = {}
    with open(hash_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_hash[row["case"]] = row["hash"]

    # Filter to clean test cases only
    clean_set = set(clean_cases)
    clean_hashes = {case: h for case, h in case_hash.items()
                    if case in clean_set}

    # Group by hash
    hash_to_cases = defaultdict(list)
    for case, h in clean_hashes.items():
        hash_to_cases[h].append(case)

    # Find groups with more than one case
    duplicate_groups = [sorted(cases) for cases in hash_to_cases.values()
                        if len(cases) > 1]

    return duplicate_groups


# ════════════════════════════════════════════════════════════════════════
# METHOD 2: METRIC-BASED DUPLICATE DETECTION
# ════════════════════════════════════════════════════════════════════════

def find_metric_duplicates(clean_cases: list, df: pd.DataFrame) -> list[list[str]]:
    """
    Detect duplicates by checking if multiple cases have identical metrics.
    This catches cases that might have different hashes due to minor
    preprocessing differences but produce identical segmentation results.
    """
    clean_set = set(clean_cases)
    df_clean = df[df["case"].isin(clean_set)].copy()

    # Create a fingerprint string from key metrics
    def make_fingerprint(row):
        parts = []
        for col in FINGERPRINT_METRICS:
            if col in row.index:
                val = row[col]
                # Round to avoid floating point noise
                if isinstance(val, float):
                    val = round(val, 4)
                parts.append(str(val))
        return "|".join(parts)

    df_clean["fingerprint"] = df_clean.apply(make_fingerprint, axis=1)

    # Group by fingerprint
    fp_groups = df_clean.groupby("fingerprint")["case"].apply(list).to_dict()

    # Find groups with more than one case
    duplicate_groups = [sorted(cases) for cases in fp_groups.values()
                        if len(cases) > 1]

    return duplicate_groups


# ════════════════════════════════════════════════════════════════════════
# MERGE AND DEDUPLICATE
# ════════════════════════════════════════════════════════════════════════

def merge_duplicate_groups(groups_a: list[list[str]],
                           groups_b: list[list[str]]) -> list[list[str]]:
    """
    Merge duplicate groups from two detection methods using union-find.
    """
    # Build a union-find structure
    parent = {}

    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Union all cases within each group
    for groups in [groups_a, groups_b]:
        for group in groups:
            for i in range(1, len(group)):
                union(group[0], group[i])

    # Rebuild groups from union-find
    final_groups = defaultdict(set)
    for case in parent:
        root = find(case)
        final_groups[root].add(case)

    # Return only groups with 2+ members
    return [sorted(cases) for cases in final_groups.values()
            if len(cases) > 1]


def select_representative(group: list[str]) -> str:
    """
    Select one representative case from a duplicate group.
    Strategy: prefer BraTS2021 IDs (newer dataset), then alphabetical.
    """
    brats2021 = [c for c in group if c.startswith("BraTS2021")]
    if brats2021:
        return sorted(brats2021)[0]
    return sorted(group)[0]


# ════════════════════════════════════════════════════════════════════════
# AGGREGATE METRICS
# ════════════════════════════════════════════════════════════════════════

def compute_aggregates(df: pd.DataFrame, cases: list) -> dict:
    """Compute aggregate metrics for a subset of cases."""
    subset = df[df["case"].isin(set(cases))]
    results = {}

    for region, metrics in LABEL_GROUPS.items():
        dice_col = f"{region}_dice"
        hd95_col = f"{region}_hd95"
        sens_col = f"{region}_sensitivity"
        spec_col = f"{region}_specificity"

        dice_vals = subset[dice_col].dropna().values
        # Filter out sentinel HD95 values (373.13 = diagonal of volume)
        hd95_vals = subset[hd95_col].dropna().values
        hd95_vals = hd95_vals[hd95_vals < 370]

        sens_vals = subset[sens_col].dropna().values
        spec_vals = subset[spec_col].dropna().values

        results[region] = {
            "n": len(dice_vals),
            "dice_mean": float(np.mean(dice_vals)) if len(dice_vals) > 0 else float("nan"),
            "dice_std": float(np.std(dice_vals)) if len(dice_vals) > 0 else float("nan"),
            "hd95_mean": float(np.mean(hd95_vals)) if len(hd95_vals) > 0 else float("nan"),
            "hd95_std": float(np.std(hd95_vals)) if len(hd95_vals) > 0 else float("nan"),
            "sens_mean": float(np.mean(sens_vals)) if len(sens_vals) > 0 else float("nan"),
            "spec_mean": float(np.mean(spec_vals)) if len(spec_vals) > 0 else float("nan"),
        }

    return results


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

def main():
    log(f"{'=' * 70}")
    log(f"  Within-Test Deduplication")
    log(f"{'=' * 70}")

    # Load clean test cases
    with open(CLEAN_CASES_JSON) as f:
        clean_cases = json.load(f)
    log(f"  Clean test cases (input): {len(clean_cases)}")

    # Load per-case metrics
    df = pd.read_csv(PER_CASE_CSV)
    log(f"  Per-case metrics loaded: {len(df)} rows")

    # ── Method 1: Hash-based detection ────────────────────────────────
    log(f"\n  METHOD 1: Hash-based duplicate detection")
    hash_groups = find_hash_duplicates(clean_cases)
    log(f"    Found {len(hash_groups)} duplicate groups via hash")
    for group in hash_groups:
        log(f"      {' ↔ '.join(group)}")

    # ── Method 2: Metric-based detection ──────────────────────────────
    log(f"\n  METHOD 2: Metric-based duplicate detection")
    metric_groups = find_metric_duplicates(clean_cases, df)
    log(f"    Found {len(metric_groups)} duplicate groups via metrics")
    for group in metric_groups:
        log(f"      {' ↔ '.join(group)}")

    # ── Merge results ─────────────────────────────────────────────────
    log(f"\n  MERGING duplicate groups...")
    all_groups = merge_duplicate_groups(hash_groups, metric_groups)
    log(f"    Total unique duplicate groups: {len(all_groups)}")

    # Count total redundant cases
    total_redundant = sum(len(g) - 1 for g in all_groups)
    log(f"    Total redundant cases to remove: {total_redundant}")

    # ── Select representatives and build final list ───────────────────
    cases_to_remove = set()
    group_details = []

    for group in all_groups:
        representative = select_representative(group)
        removed = [c for c in group if c != representative]
        cases_to_remove.update(removed)
        group_details.append({
            "group": group,
            "kept": representative,
            "removed": removed,
        })
        log(f"\n    Group: {group}")
        log(f"      Keep   : {representative}")
        log(f"      Remove : {removed}")

    # Build deduplicated list
    deduplicated_cases = [c for c in clean_cases if c not in cases_to_remove]

    log(f"\n{'=' * 70}")
    log(f"  DEDUPLICATION SUMMARY")
    log(f"{'=' * 70}")
    log(f"  Input (clean cases)        : {len(clean_cases)}")
    log(f"  Duplicate groups found     : {len(all_groups)}")
    log(f"  Redundant cases removed    : {total_redundant}")
    log(f"  Final deduplicated cases   : {len(deduplicated_cases)}")

    # ── Save outputs ──────────────────────────────────────────────────
    # 1. Duplicate groups
    dup_json = Path(OUTPUT_DIR) / "within_test_duplicates.json"
    with open(dup_json, "w") as f:
        json.dump(group_details, f, indent=2)
    log(f"\n  Saved → {dup_json}")

    # 2. Final deduplicated case list
    dedup_json = Path(OUTPUT_DIR) / "clean_test_deduplicated.json"
    with open(dedup_json, "w") as f:
        json.dump(sorted(deduplicated_cases), f, indent=2)
    log(f"  Saved → {dedup_json}")

    # ── Compute aggregate metrics ─────────────────────────────────────
    log(f"\n{'=' * 70}")
    log(f"  AGGREGATE METRICS COMPARISON")
    log(f"{'=' * 70}")

    # Three groups to compare
    groups_to_compare = [
        ("Full test set (original)", list(df[df["case"].isin(set(
            json.load(open(CLEAN_CASES_JSON)) +
            json.load(open(f"{OUTPUT_DIR}/contaminated_test_cases.json"))
        ))]["case"])),
        ("Clean (with within-test dups)", clean_cases),
        ("Clean DEDUPLICATED (final)", deduplicated_cases),
    ]

    # Compute and display
    rows = []
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("  WITHIN-TEST DEDUPLICATION REPORT")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append(f"  Original clean test cases : {len(clean_cases)}")
    report_lines.append(f"  Duplicate groups found    : {len(all_groups)}")
    report_lines.append(f"  Cases removed             : {total_redundant}")
    report_lines.append(f"  Final unique test cases   : {len(deduplicated_cases)}")
    report_lines.append("")
    report_lines.append("  DUPLICATE GROUPS:")
    for detail in group_details:
        report_lines.append(f"    {' ↔ '.join(detail['group'])}")
        report_lines.append(f"      Kept: {detail['kept']}, "
                            f"Removed: {detail['removed']}")
    report_lines.append("")

    for region in LABEL_GROUPS:
        report_lines.append(f"\n  {region}")
        report_lines.append("  " + "-" * 66)
        report_lines.append(
            f"  {'Group':<35} {'n':>4} {'Dice':>7} {'±std':>6} "
            f"{'HD95':>7} {'±std':>7}")

        for group_name, group_cases in groups_to_compare:
            stats = compute_aggregates(df, group_cases)
            r = stats[region]
            report_lines.append(
                f"  {group_name:<35} {r['n']:>4} "
                f"{r['dice_mean']:>7.4f} {r['dice_std']:>6.4f} "
                f"{r['hd95_mean']:>7.2f} {r['hd95_std']:>7.2f}")

            rows.append({
                "region": region,
                "group": group_name,
                "n_cases": r["n"],
                "mean_dice": round(r["dice_mean"], 4),
                "std_dice": round(r["dice_std"], 4),
                "mean_hd95": round(r["hd95_mean"], 4),
                "std_hd95": round(r["hd95_std"], 4),
                "mean_sensitivity": round(r["sens_mean"], 4),
                "mean_specificity": round(r["spec_mean"], 4),
            })

        # Delta between clean-with-dups and deduplicated
        stats_with = compute_aggregates(df, clean_cases)
        stats_dedup = compute_aggregates(df, deduplicated_cases)
        d_dice = (stats_dedup[region]["dice_mean"] -
                  stats_with[region]["dice_mean"])
        d_hd95 = (stats_dedup[region]["hd95_mean"] -
                  stats_with[region]["hd95_mean"])
        report_lines.append(
            f"  → Δ (deduplicated − clean): Dice {d_dice:+.4f}  "
            f"HD95 {d_hd95:+.2f}")

    # Save metrics CSV
    csv_path = Path(OUTPUT_DIR) / "metrics_final_deduplicated.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f"  Saved → {csv_path}")

    # Save report
    report_lines.append(f"\n\n{'=' * 70}")
    report_lines.append("  RECOMMENDATION FOR PAPER")
    report_lines.append("=" * 70)
    report_lines.append(
        f"\n  Report results on the {len(deduplicated_cases)}-case "
        f"deduplicated clean test set.")
    report_lines.append(
        "  This represents the true number of unique, unseen patients")
    report_lines.append(
        "  with no overlap to training, validation, or each other.")
    report_lines.append(
        f"\n  Effective evaluation: {len(deduplicated_cases)} unique patients")
    report_lines.append("=" * 70)

    report_text = "\n".join(report_lines)
    log("\n" + report_text)

    report_path = Path(OUTPUT_DIR) / "deduplication_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)
    log(f"\n  Report → {report_path}")
    log(f"  Done.")


if __name__ == "__main__":
    main()
