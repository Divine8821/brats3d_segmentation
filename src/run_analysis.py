"""
run_analysis.py
Aggregate evaluation of multi-head 3D U-Net on test split.
Computes Dice, HD95, Sensitivity, Specificity per BraTS region.
Saves per-case and aggregate results to CSV.

Usage:
    python src/run_analysis.py
"""
import sys
import csv
import json
import numpy as np
import nibabel as nib
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).parent))

from evaluate import evaluate_case, print_eval_report

# ─── CONFIG ──────────────────────────────────────────────────────────
PRED_DIR   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\predictions\multihead"
COMBINED   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\combined"
SPLIT_JSON = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\split.json"
OUT_DIR    = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis"
SPLIT      = "test"    # "val" or "test"
# ─────────────────────────────────────────────────────────────────────

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

# ── match predictions to ground truth by case name ───────────────────
with open(SPLIT_JSON) as f:
    split_data = json.load(f)

case_names = split_data[SPLIT]
pred_dir   = Path(PRED_DIR)
combined   = Path(COMBINED)

pairs = []
for name in case_names:
    pred_path = pred_dir / f"{name}_pred.nii"
    if not pred_path.exists():
        print(f"  SKIP — no prediction: {name}")
        continue

    # find GT seg file
    case_dir = combined / name
    gt_candidates = (
        list(case_dir.glob("*_seg.nii.gz")) +
        list(case_dir.glob("*_seg.nii"))
    )
    if not gt_candidates:
        print(f"  SKIP — no GT seg: {name}")
        continue

    pairs.append((name, str(pred_path), str(gt_candidates[0])))

print(f"Found {len(pairs)} matched prediction/GT pairs\n")

if len(pairs) == 0:
    print("No pairs found — check PRED_DIR and SPLIT_JSON paths")
    sys.exit(1)

# ── per-case CSV ──────────────────────────────────────────────────────
per_case_csv = Path(OUT_DIR) / "per_case_metrics.csv"
fieldnames   = [
    "case", "region",
    "Dice", "HD95", "Sensitivity", "Specificity",
    "pred_voxels", "gt_voxels"
]

# ── evaluation loop ───────────────────────────────────────────────────
all_metrics = defaultdict(lambda: defaultdict(list))
n_done = n_skip = n_error = 0

with open(per_case_csv, "w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    for i, (name, pred_path, gt_path) in enumerate(pairs):
        print(f"\n{'─'*60}")
        print(f" Case {i+1}/{len(pairs)}: {name}")

        try:
            results = evaluate_case(pred_path, gt_path)
            print_eval_report(results, case_name=name)

            for region, metrics in results.items():
                row = {"case": name, "region": region}
                row.update(metrics)
                writer.writerow(row)

                # collect for aggregate
                for metric, val in metrics.items():
                    if isinstance(val, float) and not np.isnan(val):
                        all_metrics[region][metric].append(val)

            n_done += 1

        except Exception as e:
            print(f"  ERROR: {e}")
            n_error += 1

# ── aggregate results ─────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  AGGREGATE RESULTS — {n_done} cases  ({SPLIT} split)")
print(f"{'='*60}")

agg_csv  = Path(OUT_DIR) / "aggregate_metrics.csv"
agg_rows = []

regions_order = [
    "Whole Tumor (WT)", "Tumor Core (TC)", "Enhancing Tumor (ET)",
    "NCR", "Edema", "ET"
]

print(f"\n  {'Region':<25} {'Dice':>8} {'HD95':>8} "
      f"{'Sens':>8} {'Spec':>8}  N")
print(f"  {'─'*60}")

for region in regions_order:
    if region not in all_metrics:
        continue
    m       = all_metrics[region]
    n       = len(m.get("Dice", []))
    d_mean  = float(np.mean(m["Dice"]))        if m["Dice"]        else float("nan")
    h_mean  = float(np.mean(m["HD95"]))        if m["HD95"]        else float("nan")
    s_mean  = float(np.mean(m["Sensitivity"])) if m["Sensitivity"] else float("nan")
    sp_mean = float(np.mean(m["Specificity"])) if m["Specificity"] else float("nan")
    d_std   = float(np.std(m["Dice"]))         if m["Dice"]        else float("nan")
    h_std   = float(np.std(m["HD95"]))         if m["HD95"]        else float("nan")

    h_str = f"{h_mean:>8.2f}" if not np.isnan(h_mean) else "     nan"
    print(f"  {region:<25} {d_mean:>8.4f} {h_str} "
          f"{s_mean:>8.4f} {sp_mean:>8.4f}  {n}")

    agg_rows.append({
        "region":          region,
        "mean_Dice":       round(d_mean,  4),
        "std_Dice":        round(d_std,   4),
        "mean_HD95":       round(h_mean,  4) if not np.isnan(h_mean) else "nan",
        "std_HD95":        round(h_std,   4) if not np.isnan(h_std)  else "nan",
        "mean_Sensitivity":round(s_mean,  4),
        "mean_Specificity":round(sp_mean, 4),
        "n_cases":         n,
    })

with open(agg_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
    writer.writeheader()
    writer.writerows(agg_rows)

print(f"\n{'='*60}")
print(f"  Done        : {n_done}")
print(f"  Skipped     : {n_skip}")
print(f"  Errors      : {n_error}")
print(f"  Per-case CSV: {per_case_csv}")
print(f"  Aggregate   : {agg_csv}")
print(f"{'='*60}")