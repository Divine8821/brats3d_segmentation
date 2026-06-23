"""
check_gt_quality.py
Investigates whether the GT segmentation masks differ between
BraTS2020 and BraTS2021 copies of the same duplicated scan.

Tests the hypothesis: contaminated test cases score lower not
because of leakage, but because they are evaluated against a
DIFFERENT (possibly older/lower-quality) annotation than their
BraTS2021 twin, since BraTS2021 is known to have re-annotated some
previously-overlapping cases with improved consensus labels.

For every exact-duplicate pair found by check_leakage.py:
  1. Confirm the IMAGES (FLAIR/T1/T1ce/T2) are truly identical
  2. Compare the GT SEGMENTATION masks directly
  3. Report whether GTs are identical, or differ
  4. If they differ, quantify the difference (inter-annotator Dice,
     voxel count differences per label)

Usage:
    python check_gt_quality.py

Outputs (in OUTPUT_DIR):
    gt_comparison.csv          — per-pair GT comparison
    gt_comparison_report.txt   — summary and interpretation
"""
from __future__ import annotations
import sys
import csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import nibabel as nib

# ─── CONFIG — EDIT THESE PATHS ────────────────────────────────────────
DUP_CSV      = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis\leakage\duplicate_pairs.csv"
COMBINED_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\combined"
OUTPUT_DIR   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis\leakage\gt_quality_comparison"

LABEL_GROUPS = {
    "Whole Tumor (WT)":     [1, 2, 4],
    "Tumor Core (TC)":      [1, 4],
    "Enhancing Tumor (ET)": [4],
    "NCR":                  [1],
    "Edema":                [2],
}
# ─────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory: Path, name: str, suffix: str):
    for ext in ("", ".gz"):
        f = directory / f"{name}{suffix}{ext}"
        if f.exists():
            return f
    return None


def load_image(case_dir: Path, case_name: str, suffix: str):
    f = find_file(case_dir, case_name, suffix)
    if f is None:
        return None
    return nib.load(str(f)).get_fdata(dtype=np.float32)


def load_seg(case_dir: Path, case_name: str):
    f = find_file(case_dir, case_name, "_seg.nii")
    if f is None:
        return None
    seg = nib.load(str(f)).get_fdata().astype(np.uint8)
    seg[seg == 3] = 4   # normalise label space (3 -> 4 if remapped)
    return seg


# ════════════════════════════════════════════════════════════════════
# COMPARISON METRICS
# ════════════════════════════════════════════════════════════════════

def images_identical(img_a: np.ndarray, img_b: np.ndarray,
                     tol: float = 1e-3) -> bool:
    if img_a.shape != img_b.shape:
        return False
    return bool(np.allclose(img_a, img_b, atol=tol))


def gt_dice(seg_a: np.ndarray, seg_b: np.ndarray, labels: list) -> float:
    """Dice between two GT masks for a given label group."""
    bin_a = np.isin(seg_a, labels)
    bin_b = np.isin(seg_b, labels)
    inter = np.logical_and(bin_a, bin_b).sum()
    denom = bin_a.sum() + bin_b.sum()
    if denom == 0:
        return 1.0
    return float(2 * inter) / float(denom)


def voxel_counts(seg: np.ndarray) -> dict:
    return {region: int(np.isin(seg, labels).sum())
            for region, labels in LABEL_GROUPS.items()}


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    dups = pd.read_csv(DUP_CSV)

    # CSV "type" column may use different exact-match labels depending on
    # which version of check_leakage.py generated it (e.g. "exact" or
    # "exact_cross"). Match anything starting with "exact" to be safe.
    exact_dups = dups[dups["type"].str.startswith("exact")].copy()

    log(f"{'='*60}")
    log(f"  GT Quality Comparison — Duplicate Pairs")
    log(f"{'='*60}")
    log(f"  Exact duplicate pairs in CSV: {len(exact_dups)}")
    log(f"{'='*60}\n")

    combined = Path(COMBINED_DIR)
    rows = []

    for _, row in exact_dups.iterrows():
        case_a, case_b   = row["case_a"], row["case_b"]
        split_a, split_b = row["split_a"], row["split_b"]

        # only care about train<->test (or train<->val) pairs —
        # the leakage-relevant ones
        relevant_splits = {"train", "test", "val"}
        if split_a == split_b:
            continue   # within-split duplicates aren't leakage

        dir_a = combined / case_a
        dir_b = combined / case_b

        log(f"[{len(rows)+1}] {case_a} ({split_a}) vs "
            f"{case_b} ({split_b})")

        # ── verify images truly identical ──────────────────────────────
        img_match = {}
        for suffix, mod_name in [("_flair.nii", "FLAIR"),
                                  ("_t1.nii", "T1"),
                                  ("_t1ce.nii", "T1ce"),
                                  ("_t2.nii", "T2")]:
            img_a = load_image(dir_a, case_a, suffix)
            img_b = load_image(dir_b, case_b, suffix)
            if img_a is None or img_b is None:
                img_match[mod_name] = None
            else:
                img_match[mod_name] = images_identical(img_a, img_b)

        images_all_match = all(v for v in img_match.values()
                               if v is not None)
        log(f"    Images identical per modality: {img_match}")
        log(f"    ALL modalities match: {images_all_match}")

        # ── compare GT segmentation masks ──────────────────────────────
        seg_a = load_seg(dir_a, case_a)
        seg_b = load_seg(dir_b, case_b)

        if seg_a is None or seg_b is None:
            log(f"    WARNING: missing GT for one or both cases — skip")
            continue

        gt_identical = (seg_a.shape == seg_b.shape and
                        np.array_equal(seg_a, seg_b))

        wt_dice    = gt_dice(seg_a, seg_b, LABEL_GROUPS["Whole Tumor (WT)"])
        tc_dice    = gt_dice(seg_a, seg_b, LABEL_GROUPS["Tumor Core (TC)"])
        et_dice    = gt_dice(seg_a, seg_b, LABEL_GROUPS["Enhancing Tumor (ET)"])
        ncr_dice   = gt_dice(seg_a, seg_b, LABEL_GROUPS["NCR"])
        edema_dice = gt_dice(seg_a, seg_b, LABEL_GROUPS["Edema"])

        vox_a = voxel_counts(seg_a)
        vox_b = voxel_counts(seg_b)

        log(f"    GT identical (exact match): {gt_identical}")
        log(f"    GT Dice — WT:{wt_dice:.4f} TC:{tc_dice:.4f} "
            f"ET:{et_dice:.4f} NCR:{ncr_dice:.4f} ED:{edema_dice:.4f}")
        if not gt_identical:
            log(f"    Voxel counts {case_a}: {vox_a}")
            log(f"    Voxel counts {case_b}: {vox_b}")

        rows.append({
            "case_a": case_a, "split_a": split_a,
            "case_b": case_b, "split_b": split_b,
            "images_identical": images_all_match,
            "gt_identical":     gt_identical,
            "gt_dice_wt":       round(wt_dice, 4),
            "gt_dice_tc":       round(tc_dice, 4),
            "gt_dice_et":       round(et_dice, 4),
            "gt_dice_ncr":      round(ncr_dice, 4),
            "gt_dice_edema":    round(edema_dice, 4),
            "voxels_wt_a":      vox_a["Whole Tumor (WT)"],
            "voxels_wt_b":      vox_b["Whole Tumor (WT)"],
            "voxels_ncr_a":     vox_a["NCR"],
            "voxels_ncr_b":     vox_b["NCR"],
        })

    # ── save full comparison CSV ───────────────────────────────────────
    csv_path = Path(OUTPUT_DIR) / "gt_comparison.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        log("\n  No train<->test/val duplicate pairs found to compare.")

    # ── summary statistics ─────────────────────────────────────────────
    df = pd.DataFrame(rows)
    n_total = len(df)

    report_lines = []
    report_lines.append("GT QUALITY COMPARISON REPORT")
    report_lines.append("=" * 60)
    report_lines.append("")
    report_lines.append(f"Cross-split duplicate pairs checked: {n_total}")

    if n_total > 0:
        n_img_match    = int(df["images_identical"].sum())
        n_gt_identical = int(df["gt_identical"].sum())
        n_gt_different = n_total - n_gt_identical

        report_lines.append(f"Images identical (true duplicates)  : {n_img_match}")
        report_lines.append(f"GT masks identical                  : {n_gt_identical}")
        report_lines.append(f"GT masks DIFFERENT                  : {n_gt_different}")
        report_lines.append("")

        if n_gt_different > 0:
            mean_wt_gt_dice = df[~df["gt_identical"]]["gt_dice_wt"].mean()
            report_lines.append(
                f"FINDING: {n_gt_different}/{n_total} "
                f"({n_gt_different/n_total*100:.1f}%) duplicate pairs have "
                f"DIFFERENT ground truth annotations despite identical "
                f"source images. This suggests BraTS2021 re-annotated "
                f"some previously-overlapping BraTS2020 cases. If the "
                f"older-origin GT is lower quality or less consistent, "
                f"this would explain lower Dice on the contaminated "
                f"subset WITHOUT requiring a leakage-based explanation."
            )
            report_lines.append("")
            report_lines.append(
                f"Mean inter-annotation Dice (WT) for differing pairs: "
                f"{mean_wt_gt_dice:.4f}"
            )
            report_lines.append(
                "(Lower values indicate substantial re-annotation; "
                "values close to 1.0 indicate only minor label revisions.)"
            )
        else:
            report_lines.append(
                "FINDING: All GT masks are byte-identical between "
                "duplicate pairs. This RULES OUT annotation quality "
                "differences as the explanation for the Dice gap between "
                "clean and contaminated test subsets. The cause should be "
                "investigated elsewhere — e.g. selection bias in which "
                "cases were duplicated (tumour size/type/institution), "
                "or this may simply be a statistically noisy subgroup "
                "given the moderate sample size (n=67)."
            )
    else:
        report_lines.append("")
        report_lines.append(
            "No comparable pairs were found — verify DUP_CSV path and "
            "that duplicate_pairs.csv contains train<->test/val rows."
        )

    report_text = "\n".join(report_lines)
    log("\n" + report_text)

    with open(Path(OUTPUT_DIR) / "gt_comparison_report.txt", "w") as f:
        f.write(report_text)

    log(f"\n  CSV    -> {csv_path}")
    log(f"  Report -> {Path(OUTPUT_DIR) / 'gt_comparison_report.txt'}")


if __name__ == "__main__":
    main()