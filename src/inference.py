"""
inference.py
Sliding window inference for multi-head 3D U-Net.
Supports combined BraTS2020 + BraTS2021 dataset.
Iterative self-guided morphological inference (2 passes).
Saves Pass 1 vs Pass 2 comparison to CSV.
"""
from __future__ import annotations
import sys
import time
import csv
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from scipy.ndimage import (distance_transform_edt,
                           binary_erosion, binary_dilation)
from monai.inferers import SlidingWindowInferer

from model import UNet3D

# ─── CONFIG ──────────────────────────────────────────────────────────
DEBUG          = False

COMBINED_DIR   = "/workspace/data/combined"
SPLIT_JSON     = "/workspace/data/split.json"
MODEL_PATH     = "/workspace/checkpoints/best_model.pt"
OUTPUT_DIR     = "/workspace/predictions/multihead3"
DATASET        = "test"       # "train" | "val" | "test"

DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
BASE_CH        = 32
PATCH_SIZE     = (64, 64, 64) if DEBUG else (128, 128, 128)
SW_BATCH       = 1
SW_OVERLAP     = 0.50
COMPARE_PASSES = True
MODALITIES     = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]

LABEL_NAMES = {
    0: "Background",
    1: "NCR / Non-Enhancing Tumor",
    2: "Peritumoral Edema",
    4: "Enhancing Tumor",
}
# ─────────────────────────────────────────────────────────────────────


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory: Path, name: str, suffix: str) -> Path:
    for ext in ("", ".gz"):
        f = directory / f"{name}{suffix}{ext}"
        if f.exists():
            return f
    raise FileNotFoundError(
        f"Could not find {name}{suffix}(.gz) in {directory}"
    )


def load_and_preprocess(case_dir: Path) -> tuple[torch.Tensor,
                                                  nib.Nifti1Image]:
    """
    Load 4 modalities and z-score normalise per modality on
    non-zero voxels. Identical to training preprocessing.
    Returns (1, 4, D, H, W) tensor and reference NIfTI for affine.
    """
    name    = case_dir.name
    vols    = []
    ref_img = None

    for mod in MODALITIES:
        path = find_file(case_dir, name, mod)
        img  = nib.load(str(path))
        if ref_img is None:
            ref_img = img
        vol  = img.get_fdata(dtype=np.float32)
        mask = vol > 0
        if mask.sum() > 0:
            vol[mask] -= vol[mask].mean()
            vol[mask] /= vol[mask].std() + 1e-8
        vols.append(vol)

    image  = np.stack(vols, axis=0)               # (4, D, H, W)
    tensor = torch.from_numpy(image).unsqueeze(0)  # (1, 4, D, H, W)
    return tensor, ref_img


# ════════════════════════════════════════════════════════════════════
# MORPHOLOGICAL UTILITIES
# ════════════════════════════════════════════════════════════════════

def compute_morph_from_pred(seg_np: np.ndarray) -> torch.Tensor:
    """
    Compute 4-channel morphological guidance from predicted mask.
    No ground truth needed — used for iterative inference Pass 2.
    seg_np : (D, H, W) uint8 with labels 0,1,2,4
    Returns: (4, D, H, W) float32 tensor
    """
    mask = (seg_np > 0).astype(bool)

    if mask.sum() < 10:
        return torch.zeros(4, *seg_np.shape, dtype=torch.float32)

    struct = np.ones((3, 3, 3), dtype=bool)

    dist     = distance_transform_edt(mask).astype(np.float32)
    dist    /= dist.max() + 1e-8

    eroded   = binary_erosion(
        mask, structure=struct, iterations=2
    ).astype(np.float32)

    dilated  = binary_dilation(
        mask, structure=struct, iterations=2
    ).astype(np.float32)

    boundary = (
        dilated.astype(bool) ^ eroded.astype(bool)
    ).astype(np.float32)

    return torch.from_numpy(
        np.stack([dist, eroded, dilated, boundary], axis=0)
    )


# ════════════════════════════════════════════════════════════════════
# MULTI-HEAD COMBINATION
# ════════════════════════════════════════════════════════════════════

def combine_heads(logits_ed:  torch.Tensor,
                  logits_ncr: torch.Tensor,
                  logits_et:  torch.Tensor) -> np.ndarray:
    """
    Convert three binary head predictions to one multi-class mask.
    Priority where regions overlap: ET > NCR > ED > Background.
    logits_*: (1, 2, D, H, W)
    Returns : (D, H, W) uint8 with labels 0, 1, 2, 4
    """
    prob_ed  = torch.softmax(logits_ed,  dim=1)[:, 1].squeeze()
    prob_ncr = torch.softmax(logits_ncr, dim=1)[:, 1].squeeze()
    prob_et  = torch.softmax(logits_et,  dim=1)[:, 1].squeeze()

    seg = torch.zeros(prob_ed.shape, dtype=torch.uint8)
    seg[prob_ed  > 0.5] = 2
    seg[prob_ncr > 0.5] = 1
    seg[prob_et  > 0.5] = 4

    return seg.cpu().numpy()


def model_forward(model, morph, device):
    """
    Returns a forward function compatible with SlidingWindowInferer.
    Stacks 3 binary heads into (1, 6, ...) for the inferer.
    """
    def forward_fn(x):
        m = F.interpolate(
            morph,
            size=x.shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        ed, ncr, et = model(x, m)
        return torch.cat([ed, ncr, et], dim=1)
    return forward_fn


def split_heads(pred_combined: torch.Tensor):
    """Split (1, 6, ...) back into three (1, 2, ...) tensors."""
    return (
        pred_combined[:, 0:2],
        pred_combined[:, 2:4],
        pred_combined[:, 4:6],
    )


# ════════════════════════════════════════════════════════════════════
# POST-PROCESSING
# ════════════════════════════════════════════════════════════════════

def remove_small_components(seg: np.ndarray,
                             min_voxels: int = 50) -> np.ndarray:
    """Remove connected components smaller than min_voxels."""
    cleaned = seg.copy()
    for label_val in [1, 2, 4]:
        binary          = (seg == label_val)
        labeled, n_comp = cc_label(binary)
        for comp_idx in range(1, n_comp + 1):
            if (labeled == comp_idx).sum() < min_voxels:
                cleaned[labeled == comp_idx] = 0
    return cleaned


# ════════════════════════════════════════════════════════════════════
# CSV WRITER
# ════════════════════════════════════════════════════════════════════

def save_pass_comparison(case_name:  str,
                         seg_p1:     np.ndarray,
                         seg_p2:     np.ndarray,
                         voxel_vol:  float,
                         output_dir: str):
    """
    Append Pass 1 vs Pass 2 voxel and volume comparison to CSV.
    One row per region per case — accumulates across all cases.
    """
    csv_path   = Path(output_dir) / "pass_comparison.csv"
    file_exists = csv_path.exists()

    regions = [
        ("WT",    lambda s: int(np.isin(s, [1, 2, 4]).sum())),
        ("TC",    lambda s: int(np.isin(s, [1, 4]).sum())),
        ("NCR",   lambda s: int((s == 1).sum())),
        ("Edema", lambda s: int((s == 2).sum())),
        ("ET",    lambda s: int((s == 4).sum())),
    ]

    rows = []
    for region_name, fn in regions:
        v1       = fn(seg_p1)
        v2       = fn(seg_p2)
        delta    = v2 - v1
        vol1_cc  = round(v1 * voxel_vol / 1000, 3)
        vol2_cc  = round(v2 * voxel_vol / 1000, 3)
        delta_cc = round(delta * voxel_vol / 1000, 3)
        pct      = round((delta / max(v1, 1)) * 100, 2)

        rows.append({
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "case":         case_name,
            "region":       region_name,
            "pass1_voxels": v1,
            "pass2_voxels": v2,
            "delta_voxels": delta,
            "pass1_cc":     vol1_cc,
            "pass2_cc":     vol2_cc,
            "delta_cc":     delta_cc,
            "pct_change":   pct,
        })

    fieldnames = [
        "timestamp", "case", "region",
        "pass1_voxels", "pass2_voxels", "delta_voxels",
        "pass1_cc", "pass2_cc", "delta_cc", "pct_change",
    ]

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f"  CSV updated → {csv_path.name}")


# ════════════════════════════════════════════════════════════════════
# CORE INFERENCE
# ════════════════════════════════════════════════════════════════════

def run_inference(case_dir:    str,
                  model:       torch.nn.Module,
                  output_path: str,
                  inferer:     SlidingWindowInferer) -> dict:
    """
    Two-pass iterative inference on one case.
    Pass 1 — zero morph tensor (no guidance)
    Pass 2 — self-guided morph from Pass 1 prediction
    """
    case_dir    = Path(case_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    name        = case_dir.name

    print(f"\n{'─'*60}")
    print(f"  Case: {name}")

    t0              = time.time()
    tensor, ref_img = load_and_preprocess(case_dir)
    tensor          = tensor.to(DEVICE)
    model.eval()

    # ── PASS 1 — zero morph ──────────────────────────────────────────
    print("  Pass 1 — zero morph...")
    morph_p1 = torch.zeros(1, 4, *tensor.shape[2:], device=DEVICE)

    with torch.no_grad():
        pred_p1 = inferer(
            tensor, model_forward(model, morph_p1, DEVICE)
        )

    ed_p1, ncr_p1, et_p1 = split_heads(pred_p1)
    seg_p1 = combine_heads(ed_p1, ncr_p1, et_p1)
    seg_p1 = remove_small_components(seg_p1, min_voxels=50)
    wt_p1  = int(np.isin(seg_p1, [1, 2, 4]).sum())
    print(f"    Tumour voxels: {wt_p1:,}")

    # ── compute morph from Pass 1 ────────────────────────────────────
    print("  Computing morph from Pass 1...")
    morph_np = compute_morph_from_pred(seg_p1)
    morph_p2 = morph_np.unsqueeze(0).to(DEVICE)

    # ── PASS 2 — self-guided morph ───────────────────────────────────
    print("  Pass 2 — self-guided morph...")
    with torch.no_grad():
        pred_p2 = inferer(
            tensor, model_forward(model, morph_p2, DEVICE)
        )

    ed_p2, ncr_p2, et_p2 = split_heads(pred_p2)
    seg_p2 = combine_heads(ed_p2, ncr_p2, et_p2)
    seg_p2 = remove_small_components(seg_p2, min_voxels=50)
    wt_p2  = int(np.isin(seg_p2, [1, 2, 4]).sum())
    print(f"    Tumour voxels: {wt_p2:,}")

    # ── compare passes ───────────────────────────────────────────────
    zooms     = ref_img.header.get_zooms()
    voxel_vol = float(zooms[0] * zooms[1] * zooms[2])

    if COMPARE_PASSES:
        print(f"\n  {'Region':<22} {'Pass1':>8}  {'Pass2':>8}  "
              f"{'Delta':>8}")
        print(f"  {'─'*52}")

        compare_regions = [
            ("WT",    None, "WT"),
            ("TC",    None, "TC"),
            ("NCR",   1,    None),
            ("Edema", 2,    None),
            ("ET",    4,    None),
        ]
        for rname, lbl, composite in compare_regions:
            if lbl is not None:
                v1 = int((seg_p1 == lbl).sum())
                v2 = int((seg_p2 == lbl).sum())
            elif composite == "WT":
                v1 = int(np.isin(seg_p1, [1, 2, 4]).sum())
                v2 = int(np.isin(seg_p2, [1, 2, 4]).sum())
            else:
                v1 = int(np.isin(seg_p1, [1, 4]).sum())
                v2 = int(np.isin(seg_p2, [1, 4]).sum())

            delta = v2 - v1
            sign  = "+" if delta >= 0 else ""
            print(f"  {rname:<22} {v1:>8,}  {v2:>8,}  "
                  f"{sign}{delta:>7,}")

        # save CSV — appends one row per region per case
        save_pass_comparison(
            case_name  = name,
            seg_p1     = seg_p1,
            seg_p2     = seg_p2,
            voxel_vol  = voxel_vol,
            output_dir = OUTPUT_DIR,
        )

    # ── save final NIfTI (Pass 2) ────────────────────────────────────
    seg_final = seg_p2
    out_img   = nib.Nifti1Image(
        seg_final.astype(np.uint8),
        affine=ref_img.affine,
        header=ref_img.header,
    )
    nib.save(out_img, str(output_path))

    elapsed = time.time() - t0
    print(f"\n  Saved → {output_path.name}  ({elapsed:.1f}s)")

    # ── volume summary ───────────────────────────────────────────────
    summary = {}
    print(f"\n  {'Region':<30} {'Voxels':>8}  {'Volume (cc)':>12}")
    print(f"  {'─'*54}")

    for label, label_name in LABEL_NAMES.items():
        if label == 0:
            continue
        n_vox  = int((seg_final == label).sum())
        vol_cc = round(n_vox * voxel_vol / 1000.0, 3)
        summary[label_name] = {"voxels": n_vox, "volume_cc": vol_cc}
        print(f"  {label_name:<30} {n_vox:>8}  {vol_cc:>11.3f} cc")

    for region, labels_in in [
        ("Whole Tumor  (WT)", [1, 2, 4]),
        ("Tumor Core   (TC)", [1, 4]),
        ("Enhancing    (ET)", [4]),
    ]:
        n_vox = int(np.isin(seg_final, labels_in).sum())
        print(f"  {region:<30} {n_vox:>8}  "
              f"{n_vox * voxel_vol / 1000:>11.3f} cc")

    return summary


# ════════════════════════════════════════════════════════════════════
# MODEL LOADER
# ════════════════════════════════════════════════════════════════════

def load_model() -> torch.nn.Module:
    print(f"Loading model : {MODEL_PATH}")
    print(f"Split         : {DATASET}")
    print(f"Device        : {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU  : {torch.cuda.get_device_name(0)}")
        print(f"VRAM : "
              f"{torch.cuda.get_device_properties(0).total_memory // 1024**2}"
              f" MB")

    model = UNet3D(base=BASE_CH).to(DEVICE)
    ckpt  = torch.load(
        MODEL_PATH, map_location=DEVICE, weights_only=False
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params        : {n_params:,}")
    print(f"Epoch         : {ckpt['epoch']}  "
          f"val Dice: {ckpt.get('val_dice', 'n/a')}")
    return model


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    import json

    with open(SPLIT_JSON) as f:
        split_data = json.load(f)

    case_names = split_data[DATASET]

    if DEBUG:
        case_names = case_names[:4]
        print(f"[DEBUG] {len(case_names)} cases only")

    combined = Path(COMBINED_DIR)
    cases    = [combined / n for n in case_names
                if (combined / n).exists()]
    missing  = [n for n in case_names
                if not (combined / n).exists()]

    if missing:
        print(f"WARNING: {len(missing)} cases not found:")
        for m in missing[:5]:
            print(f"  {m}")

    print(f"\n{'='*60}")
    print(f"  Multi-Head Inference Pipeline")
    print(f"{'='*60}")
    print(f"  Split       : {DATASET}")
    print(f"  Cases found : {len(cases)}")
    print(f"  Output      : {OUTPUT_DIR}")

    net     = load_model()
    inferer = SlidingWindowInferer(
        roi_size      = PATCH_SIZE,
        sw_batch_size = SW_BATCH,
        overlap       = SW_OVERLAP,
        mode          = "gaussian",
    )

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    t_total       = time.time()

    for i, case_dir in enumerate(cases):
        name        = case_dir.name
        output_path = output_dir / f"{name}_pred.nii"

        if output_path.exists():
            print(f"\n  [{i+1}/{len(cases)}] skipping {name} "
                  f"— already exists")
            continue

        try:
            summary = run_inference(
                case_dir    = str(case_dir),
                model       = net,
                output_path = str(output_path),
                inferer     = inferer,
            )
            all_summaries[name] = summary

        except FileNotFoundError as e:
            print(f"\n  [{i+1}/{len(cases)}] SKIP — {e}")
        except RuntimeError as e:
            print(f"\n  [{i+1}/{len(cases)}] ERROR — {e}")
            if "out of memory" in str(e).lower():
                print("  OOM: reduce SW_BATCH to 1")
                torch.cuda.empty_cache()

    total_time = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  Inference complete")
    print(f"  Cases processed : {len(all_summaries)}")
    print(f"  Total time      : {total_time / 60:.1f} min")
    print(f"  Output          : {OUTPUT_DIR}")
    print(f"  CSV             : {OUTPUT_DIR}/pass_comparison.csv")
    print(f"{'='*60}")

    # ── aggregate CSV summary ─────────────────────────────────────────
    csv_path = Path(OUTPUT_DIR) / "pass_comparison.csv"
    if csv_path.exists():
        try:
            import csv as csv_mod
            from collections import defaultdict

            region_deltas = defaultdict(list)
            region_pcts   = defaultdict(list)

            with open(csv_path) as f:
                reader = csv_mod.DictReader(f)
                for row in reader:
                    r = row["region"]
                    region_deltas[r].append(int(row["delta_voxels"]))
                    region_pcts[r].append(float(row["pct_change"]))

            print(f"\n  Pass 1 → Pass 2 aggregate change "
                  f"({len(all_summaries)} cases):")
            print(f"  {'Region':<10} {'Mean Δ vx':>12}  "
                  f"{'Mean Δ %':>10}")
            print(f"  {'─'*36}")
            for region in ["WT", "TC", "NCR", "Edema", "ET"]:
                if region in region_deltas:
                    d  = region_deltas[region]
                    p  = region_pcts[region]
                    md = sum(d) / len(d)
                    mp = sum(p) / len(p)
                    sign = "+" if md >= 0 else ""
                    print(f"  {region:<10} {sign}{md:>11.1f}  "
                          f"{sign}{mp:>9.2f}%")

        except Exception as e:
            print(f"  Could not aggregate CSV: {e}")


if __name__ == "__main__":
    main()