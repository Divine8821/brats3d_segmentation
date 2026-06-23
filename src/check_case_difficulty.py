"""
check_case_difficulty.py
Compares intrinsic case difficulty (tumour size, NCR proportion)
between the clean and contaminated test subsets, to test whether
the Dice gap is explained by selection bias rather than leakage
or annotation quality.

Usage:
    python check_case_difficulty.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nibabel as nib

# ─── CONFIG — EDIT THESE PATHS ────────────────────────────────────────
SPLIT_JSON   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\split.json"
COMBINED_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\combined"
CLEAN_JSON   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis\leakage\clean_test_cases.txt"
CONTAM_JSON  = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis\leakage\contaminated_test_cases.txt"
OUTPUT_CSV   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis\leakage\case_difficulty.csv"

LABEL_GROUPS = {
    "WT":  [1, 2, 4],
    "TC":  [1, 4],
    "ET":  [4],
    "NCR": [1],
    "ED":  [2],
}
# ─────────────────────────────────────────────────────────────────────


def find_file(directory, name, suffix):
    for ext in ("", ".gz"):
        f = directory / f"{name}{suffix}{ext}"
        if f.exists():
            return f
    return None


def main():
    with open(CLEAN_JSON) as f:
        clean_cases = set(line.strip() for line in f)
    with open(CONTAM_JSON) as f:
        contam_cases = set(line.strip() for line in f)

    combined = Path(COMBINED_DIR)
    rows = []

    all_cases = list(clean_cases) + list(contam_cases)
    print(f"Processing {len(all_cases)} cases...")

    for i, case_name in enumerate(all_cases):
        case_dir = combined / case_name
        seg_path = find_file(case_dir, case_name, "_seg.nii")
        if seg_path is None:
            continue

        seg = nib.load(str(seg_path)).get_fdata().astype(np.uint8)
        seg[seg == 3] = 4

        group = "clean" if case_name in clean_cases else "contaminated"

        row = {"case": case_name, "group": group}
        for region, labels in LABEL_GROUPS.items():
            row[f"voxels_{region}"] = int(np.isin(seg, labels).sum())
        rows.append(row)

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(all_cases)}]")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*60}")
    print(f"  Case Difficulty Comparison: Clean vs Contaminated")
    print(f"{'='*60}\n")

    for region in LABEL_GROUPS:
        col = f"voxels_{region}"
        clean_vals  = df[df["group"] == "clean"][col]
        contam_vals = df[df["group"] == "contaminated"][col]

        print(f"{region}:")
        print(f"  Clean        n={len(clean_vals):3d}  "
              f"mean={clean_vals.mean():9.1f}  median={clean_vals.median():9.1f}")
        print(f"  Contaminated n={len(contam_vals):3d}  "
              f"mean={contam_vals.mean():9.1f}  median={contam_vals.median():9.1f}")

        # flag small-tumour cases (a common proxy for "harder" cases)
        clean_small  = (clean_vals < clean_vals.median() * 0.3).sum()
        contam_small = (contam_vals < clean_vals.median() * 0.3).sum()
        print(f"  Small-tumour cases (<30% of clean median): "
              f"clean={clean_small}/{len(clean_vals)} "
              f"({clean_small/len(clean_vals)*100:.0f}%)  "
              f"contaminated={contam_small}/{len(contam_vals)} "
              f"({contam_small/len(contam_vals)*100:.0f}%)")

        # statistical test
        from scipy import stats
        if len(clean_vals) > 0 and len(contam_vals) > 0:
            stat, p = stats.mannwhitneyu(clean_vals, contam_vals,
                                         alternative='two-sided')
            sig = "***" if p < 0.001 else "**" if p < 0.01 else \
                  "*" if p < 0.05 else "ns"
            print(f"  Mann-Whitney U test: p={p:.4f} {sig}")
        print()

    print(f"CSV saved -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()