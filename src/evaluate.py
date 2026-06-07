"""
evaluate.py
Evaluation metrics for multi-head 3D U-Net predictions.
Computes Dice, HD95, Sensitivity, Specificity per BraTS region.

BraTS composite regions:
  WT — Whole Tumour    : labels 1 + 2 + 4
  TC — Tumour Core     : labels 1 + 4
  ET — Enhancing Tumour: label  4

Label convention (both pred and GT must be in same space):
  0 = Background
  1 = NCR / Non-Enhancing Tumour
  2 = Peritumoral Oedema
  4 = Enhancing Tumour

Usage:
  from evaluate import evaluate_case, print_eval_report
  results = evaluate_case(pred_path, gt_path)
"""
from __future__ import annotations
import numpy as np
import nibabel as nib
from pathlib import Path


# ════════════════════════════════════════════════════════════════════
# LOW-LEVEL METRICS
# ════════════════════════════════════════════════════════════════════

def dice_score(pred_bin: np.ndarray,
               gt_bin:   np.ndarray,
               smooth:   float = 1e-6) -> float:
    """Binary Dice Similarity Coefficient."""
    pred_bin = pred_bin.astype(bool)
    gt_bin   = gt_bin.astype(bool)
    # both empty = perfect agreement
    if pred_bin.sum() == 0 and gt_bin.sum() == 0:
        return 1.0
    inter = (pred_bin & gt_bin).sum()
    denom = pred_bin.sum() + gt_bin.sum()
    return float(2 * inter + smooth) / float(denom + smooth)


def sensitivity(pred_bin: np.ndarray,
                gt_bin:   np.ndarray,
                smooth:   float = 1e-6) -> float:
    """True positive rate — proportion of GT positives detected."""
    pred_bin = pred_bin.astype(bool)
    gt_bin   = gt_bin.astype(bool)
    if gt_bin.sum() == 0:
        return 1.0 if pred_bin.sum() == 0 else 0.0
    tp = (pred_bin & gt_bin).sum()
    fn = (~pred_bin & gt_bin).sum()
    return float(tp + smooth) / float(tp + fn + smooth)


def specificity(pred_bin: np.ndarray,
                gt_bin:   np.ndarray,
                smooth:   float = 1e-6) -> float:
    """True negative rate — proportion of GT negatives correctly rejected."""
    pred_bin = pred_bin.astype(bool)
    gt_bin   = gt_bin.astype(bool)
    tn = (~pred_bin & ~gt_bin).sum()
    fp = (pred_bin & ~gt_bin).sum()
    return float(tn + smooth) / float(tn + fp + smooth)


def hausdorff95(pred_bin: np.ndarray,
                gt_bin:   np.ndarray) -> float:
    """
    95th percentile Hausdorff distance between binary surfaces.
    Returns nan if either mask is empty.
    """
    from scipy.ndimage import distance_transform_edt

    pred_bin = pred_bin.astype(bool)
    gt_bin   = gt_bin.astype(bool)

    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return float("nan")

    # surface points = voxels adjacent to background
    pred_surf = pred_bin ^ _erode(pred_bin)
    gt_surf   = gt_bin   ^ _erode(gt_bin)

    # distance from each surface point to the other surface
    dist_pred_to_gt = distance_transform_edt(~gt_bin  )[pred_surf]
    dist_gt_to_pred = distance_transform_edt(~pred_bin)[gt_surf]

    all_dists = np.concatenate([dist_pred_to_gt, dist_gt_to_pred])
    return float(np.percentile(all_dists, 95))


def _erode(mask: np.ndarray) -> np.ndarray:
    """Simple 6-connected erosion for surface extraction."""
    from scipy.ndimage import binary_erosion
    return binary_erosion(mask)


# ════════════════════════════════════════════════════════════════════
# REGION DEFINITIONS
# ════════════════════════════════════════════════════════════════════

REGIONS = {
    "Whole Tumor (WT)":      [1, 2, 4],
    "Tumor Core (TC)":       [1, 4],
    "Enhancing Tumor (ET)":  [4],
}

# individual label metrics (binary per label)
LABEL_REGIONS = {
    "NCR":   [1],
    "Edema": [2],
    "ET":    [4],
}


def _make_binary(seg: np.ndarray, labels: list) -> np.ndarray:
    out = np.zeros_like(seg, dtype=bool)
    for lbl in labels:
        out |= (seg == lbl)
    return out


# ════════════════════════════════════════════════════════════════════
# PER-CASE EVALUATION
# ════════════════════════════════════════════════════════════════════

def evaluate_case(pred_path: str,
                  gt_path:   str) -> dict:
    """
    Compute Dice, HD95, Sensitivity, Specificity for one case.
    Both pred and GT must be in original BraTS label space:
      0 = Background, 1 = NCR, 2 = Edema, 4 = ET

    Returns nested dict:
      {region_name: {Dice, HD95, Sensitivity, Specificity,
                     pred_voxels, gt_voxels}}
    """
    pred = nib.load(pred_path).get_fdata().astype(np.uint8)
    gt   = nib.load(gt_path).get_fdata().astype(np.uint8)

    # normalise to same label space — both should have 4 for ET
    pred[pred == 3] = 4   # safety remap if model output wasn't remapped
    gt[gt   == 3]   = 4   # safety remap

    results = {}

    # BraTS composite regions
    for region_name, labels in REGIONS.items():
        p_bin = _make_binary(pred, labels)
        g_bin = _make_binary(gt,   labels)

        results[region_name] = {
            "Dice":         dice_score(p_bin, g_bin),
            "HD95":         hausdorff95(p_bin, g_bin),
            "Sensitivity":  sensitivity(p_bin, g_bin),
            "Specificity":  specificity(p_bin, g_bin),
            "pred_voxels":  int(p_bin.sum()),
            "gt_voxels":    int(g_bin.sum()),
        }

    # individual label metrics
    for region_name, labels in LABEL_REGIONS.items():
        p_bin = _make_binary(pred, labels)
        g_bin = _make_binary(gt,   labels)

        results[region_name] = {
            "Dice":         dice_score(p_bin, g_bin),
            "HD95":         hausdorff95(p_bin, g_bin),
            "Sensitivity":  sensitivity(p_bin, g_bin),
            "Specificity":  specificity(p_bin, g_bin),
            "pred_voxels":  int(p_bin.sum()),
            "gt_voxels":    int(g_bin.sum()),
        }

    return results


def print_eval_report(results: dict, case_name: str = ""):
    """Pretty-print evaluation results for one case."""
    header = f" Evaluation Report  {case_name}"
    print(f"\n{'='*60}")
    print(f"{header}")
    print(f"{'='*60}")

    for region, metrics in results.items():
        print(f"\n  {region}")
        for k, v in metrics.items():
            if k in ("pred_voxels", "gt_voxels"):
                print(f"    {k:<20} {v:>10,}")
            elif isinstance(v, float):
                if np.isnan(v):
                    print(f"    {k:<20} {'nan':>10}")
                else:
                    print(f"    {k:<20} {v:>10.4f}")