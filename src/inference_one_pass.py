"""
inference.py
Sliding window inference for multi-head 3D U-Net.
Supports combined BraTS2020 + BraTS2021 dataset.
Single-pass inference (no morphological self-guidance).
"""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from monai.inferers import SlidingWindowInferer

from model import UNet3D

# ─── CONFIG ──────────────────────────────────────────────────────────
DEBUG        = False

COMBINED_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\combined"
SPLIT_JSON   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\split.json"
MODEL_PATH   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\checkpoints\best_model.pt"
OUTPUT_DIR   = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\predictions\multihead_one_pass"
DATASET      = "test"       # "train" | "val" | "test"

DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
BASE_CH      = 32
PATCH_SIZE   = (64, 64, 64)  if DEBUG else (128, 128, 128)
SW_BATCH     = 1
SW_OVERLAP   = 0.5
MODALITIES   = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]

LABEL_NAMES  = {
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
    Load 4 modalities and z-score normalise per modality on non-zero
    voxels. Identical to training preprocessing.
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

    image  = np.stack(vols, axis=0)              # (4, D, H, W)
    tensor = torch.from_numpy(image).unsqueeze(0) # (1, 4, D, H, W)
    return tensor, ref_img


# ════════════════════════════════════════════════════════════════════
# MULTI-HEAD COMBINATION
# ════════════════════════════════════════════════════════════════════

def combine_heads(logits_ed:  torch.Tensor,
                  logits_ncr: torch.Tensor,
                  logits_et:  torch.Tensor) -> np.ndarray:
    """
    Convert three binary head predictions to one multi-class mask.
    Priority where regions overlap: ET > NCR > ED > Background
    logits_*: (1, 2, D, H, W)
    Returns:  (D, H, W) uint8 with labels 0,1,2,4
    """
    prob_ed  = torch.softmax(logits_ed,  dim=1)[:, 1].squeeze()
    prob_ncr = torch.softmax(logits_ncr, dim=1)[:, 1].squeeze()
    prob_et  = torch.softmax(logits_et,  dim=1)[:, 1].squeeze()

    seg = torch.zeros(prob_ed.shape, dtype=torch.uint8)

    # apply in priority order — higher priority overwrites lower
    seg[prob_ed  > 0.5] = 2   # edema       (label 2)
    seg[prob_ncr > 0.5] = 1   # NCR         (label 1)
    seg[prob_et  > 0.5] = 4   # ET          (label 4)

    return seg.cpu().numpy()


def model_forward(model, morph, device):
    """
    Returns a forward function for SlidingWindowInferer.
    Stacks 3 binary heads into (1, 6, ...) for the inferer,
    then splits back after inference.
    """
    def forward_fn(x):
        m = F.interpolate(
            morph, size=x.shape[2:],
            mode="trilinear", align_corners=False
        )
        ed, ncr, et = model(x, m)
        return torch.cat([ed, ncr, et], dim=1)  # (1, 6, D, H, W)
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
# INFERENCE
# ════════════════════════════════════════════════════════════════════

def run_inference(case_dir:    str,
                  model:       torch.nn.Module,
                  output_path: str,
                  inferer:     SlidingWindowInferer) -> dict:
    """
    Run single-pass inference on one case (zero morph — no guidance).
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

    # ── single pass — zero morph ─────────────────────────────────────
    print("  Running inference (zero morph)...")
    morph = torch.zeros(
        1, 4, *tensor.shape[2:], device=DEVICE
    )

    with torch.no_grad():
        pred = inferer(tensor, model_forward(model, morph, DEVICE))

    ed, ncr, et = split_heads(pred)
    seg_final   = combine_heads(ed, ncr, et)
    seg_final   = remove_small_components(seg_final, min_voxels=50)

    wt = int(np.isin(seg_final, [1, 2, 4]).sum())
    print(f"    Tumour voxels: {wt:,}")

    # ── save NIfTI ───────────────────────────────────────────────────
    out_img = nib.Nifti1Image(
        seg_final.astype(np.uint8),
        affine=ref_img.affine,
        header=ref_img.header,
    )
    nib.save(out_img, str(output_path))

    elapsed = time.time() - t0
    print(f"\n  Saved → {output_path.name}  ({elapsed:.1f}s)")

    # ── volume summary ───────────────────────────────────────────────
    zooms     = ref_img.header.get_zooms()
    voxel_vol = float(zooms[0] * zooms[1] * zooms[2])
    summary   = {}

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
        ("Whole Tumor  (WT)", [1,2,4]),
        ("Tumor Core   (TC)", [1,4]),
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
              f"{torch.cuda.get_device_properties(0).total_memory//1024**2} MB")

    model = UNet3D(base=BASE_CH).to(DEVICE)
    ckpt  = torch.load(MODEL_PATH, map_location=DEVICE,
                       weights_only=False)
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

    # load split to get case names for the requested split
    with open(SPLIT_JSON) as f:
        split_data = json.load(f)

    case_names = split_data[DATASET]

    if DEBUG:
        case_names = case_names[:4]
        print(f"[DEBUG] running on {len(case_names)} cases only")

    # resolve full paths
    combined  = Path(COMBINED_DIR)
    cases     = [combined / name for name in case_names
                 if (combined / name).exists()]
    missing   = [name for name in case_names
                 if not (combined / name).exists()]

    if missing:
        print(f"WARNING: {len(missing)} cases not found in combined dir:")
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
    print(f"  Total time      : {total_time/60:.1f} min")
    print(f"  Output          : {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()