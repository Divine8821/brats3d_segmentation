"""
run_xai.py — XAI saliency maps for UNet3D (RunPod)
====================================================
Imports model.py, morphology.py, dataset.py directly.
Place this file in the same directory as those modules (e.g. /workspace/src/).

Run all 10 cases:
    python run_xai.py

Run one case, one method:
    python run_xai.py --case-id BraTS2020_001 --methods smoothgrad --heads ET

Outputs per (case, method, head):
    /workspace/xai_outputs/BraTS2020_001_ET_smoothgrad.npy
    /workspace/xai_outputs/BraTS2020_001_ET_smoothgrad.png
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── import your existing modules ─────────────────────────────────────────────
# Assumes run_xai.py sits alongside model.py / morphology.py / dataset.py
sys.path.insert(0, str(Path(__file__).parent))

from model      import UNet3D
from morphology import morphological_maps
from dataset    import find_file, load_nii, get_val_transforms, MODALITIES

# ---------------------------------------------------------------------------
# CONFIG  — edit these if your paths differ
# ---------------------------------------------------------------------------
CHECKPOINT = "/workspace/best_model.pt"
DATA_DIR   = "/workspace/data/test"
OUT_DIR    = "/workspace/xai_outputs"

# Head index mapping — must match model.py forward() output order
HEADS = {"ED": 0, "NCR": 1, "ET": 2}

# FLAIR is index 0 in MODALITIES = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]
DISPLAY_MODALITY = 0


# ---------------------------------------------------------------------------
# DATA LOADING  — mirrors BraTSCombinedTest.__getitem__ exactly
# ---------------------------------------------------------------------------

def load_case(case_dir: Path, device: str):
    """
    Load one NIfTI case folder using the same pipeline as BraTSCombinedTest.

    Returns
    -------
    image : Tensor [1, 4, D, H, W]  — z-score normalised (same as val/test)
    morph : Tensor [1, 4, D, H, W]  — morphological guidance from seg
    seg   : ndarray [D, H, W]        — ground-truth labels (for overlay contour)
    """
    name = case_dir.name

    # stack 4 modalities — same order as dataset.py MODALITIES
    vols = [load_nii(find_file(case_dir, name, mod)) for mod in MODALITIES]
    image_np = np.stack(vols, axis=0)   # (4, D, H, W)

    # load seg and remap ET 4→3 (matches dataset.py)
    seg_np = load_nii(find_file(case_dir, name, "_seg.nii")).astype(np.uint8)
    seg_np[seg_np == 4] = 3

    # apply val transforms: NormalizeIntensityd + ToTensord
    transforms = get_val_transforms()
    result     = transforms({"image": image_np, "label": seg_np[None]})
    image_t    = result["image"]   # Tensor (4, D, H, W)

    # morph maps — try cache first, compute on-the-fly otherwise
    cache = case_dir / f"{name}.morph.pt"
    if cache.exists():
        morph_t = torch.load(cache, weights_only=True)
    else:
        morph_t = morphological_maps(seg_np.astype(np.float32))

    image = image_t.unsqueeze(0).float().to(device)   # (1,4,D,H,W)
    morph = morph_t.unsqueeze(0).float().to(device)   # (1,4,D,H,W)

    return image, morph, seg_np


def discover_cases(data_dir: Path, case_id: str = None):
    if case_id:
        d = data_dir / case_id
        if not d.is_dir():
            raise FileNotFoundError(f"Case folder not found: {d}")
        return [d]
    cases = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    if not cases:
        raise FileNotFoundError(f"No case folders found in {data_dir}")
    return cases


# ---------------------------------------------------------------------------
# XAI METHODS
# ---------------------------------------------------------------------------

def _get_score(outputs, head_idx: int) -> torch.Tensor:
    """Mean class-1 (tumour) softmax probability — scalar relevance score."""
    return torch.softmax(outputs[head_idx], dim=1)[:, 1].mean()


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x - x.min()
    return x / (x.max() + 1e-8)


# ── Input × Gradient ─────────────────────────────────────────────────────────

def input_x_gradient(model, image, morph, head_idx: int) -> np.ndarray:
    """Saliency = |input · ∂score/∂input| summed over modalities. One pass."""
    model.eval()
    img = image.detach().clone().requires_grad_(True)
    outputs = model(img, morph)
    score   = _get_score(outputs, head_idx)
    model.zero_grad()
    score.backward()

    grad     = img.grad.detach()
    saliency = torch.abs(img.detach() * grad).sum(dim=1)   # (B,D,H,W)
    return saliency[0].cpu().numpy()


# ── SmoothGrad ───────────────────────────────────────────────────────────────

def smoothgrad(model, image, morph, head_idx: int,
               n_samples: int = 50, noise_level: float = 0.1) -> np.ndarray:
    """Average |∂score/∂noisy_input| over n_samples perturbations."""
    model.eval()
    grads     = []
    noise_std = float(noise_level * (image.max() - image.min()))

    for _ in range(n_samples):
        noisy = (image + torch.randn_like(image) * noise_std).detach().clone()
        noisy.requires_grad_(True)
        outputs = model(noisy, morph)
        score   = _get_score(outputs, head_idx)
        model.zero_grad()
        score.backward()
        grads.append(torch.abs(noisy.grad.detach()).sum(dim=1)[0].cpu().numpy())
        del noisy, outputs, score
        torch.cuda.empty_cache()

    return np.mean(np.stack(grads), axis=0)


# ── Guided Backpropagation (true — ReLU backward hooks) ──────────────────────

class _GuidedBackprop:
    """
    True Guided Backprop: clamp negative gradients at every ReLU backward pass.
    Hooks are registered on enter and always removed on exit.
    """
    def __init__(self, model):
        self.model  = model
        self._hooks = [
            m.register_backward_hook(self._clamp_hook)
            for m in model.modules()
            if isinstance(m, nn.ReLU)
        ]

    @staticmethod
    def _clamp_hook(module, grad_input, grad_output):
        return (torch.clamp(grad_input[0], min=0.0),)

    def run(self, image, morph, head_idx: int) -> np.ndarray:
        self.model.eval()
        img = image.detach().clone().requires_grad_(True)
        outputs  = self.model(img, morph)
        score    = _get_score(outputs, head_idx)
        self.model.zero_grad()
        score.backward()
        guided   = torch.clamp(img.grad.detach(), min=0.0)
        saliency = guided.sum(dim=1)   # (B,D,H,W)
        return saliency[0].cpu().numpy()

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []


def guided_backprop(model, image, morph, head_idx: int) -> np.ndarray:
    gbp = _GuidedBackprop(model)
    try:
        return gbp.run(image, morph, head_idx)
    finally:
        gbp.remove()


# ---------------------------------------------------------------------------
# SAVING
# ---------------------------------------------------------------------------

def save_overlay(image: torch.Tensor, saliency: np.ndarray,
                 seg: np.ndarray, out_png: str,
                 modality: int = DISPLAY_MODALITY):
    """
    3-panel PNG — FLAIR background | saliency | overlay with GT contour.
    Axial slice is auto-selected as the one with highest total saliency.
    """
    image_np  = image.detach().cpu().numpy()[0, modality]   # (D,H,W)
    saliency  = _normalize(saliency)
    slice_idx = int(np.argmax(saliency.sum(axis=(1, 2))))

    img_sl = image_np[slice_idx]
    sal_sl = saliency[slice_idx]
    seg_sl = seg[slice_idx]

    img_norm = (img_sl - img_sl.min()) / (img_sl.max() - img_sl.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5),
                             gridspec_kw={"wspace": 0.04})
    fig.patch.set_facecolor("#111111")
    for ax in axes:
        ax.axis("off")

    axes[0].imshow(img_norm, cmap="gray")
    axes[0].set_title("FLAIR", color="white", fontsize=9, pad=4)

    axes[1].imshow(sal_sl, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Saliency", color="white", fontsize=9, pad=4)

    axes[2].imshow(img_norm, cmap="gray")
    axes[2].imshow(sal_sl, cmap="hot", alpha=0.5, vmin=0, vmax=1)
    if seg_sl.max() > 0:
        axes[2].contour(seg_sl, levels=[0.5], colors=["yellow"], linewidths=[0.8])
    axes[2].set_title(f"Overlay  (slice {slice_idx})", color="white",
                      fontsize=9, pad=4)

    plt.savefig(out_png, dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# CORE RUNNER
# ---------------------------------------------------------------------------

def run_xai(model, image, morph, seg, output_dir: str, case_id: str,
            methods: list, heads: list,
            sg_samples: int = 50, sg_noise: float = 0.1):

    os.makedirs(output_dir, exist_ok=True)
    total = len(methods) * len(heads)
    done  = 0

    for head_name in heads:
        if head_name not in HEADS:
            warnings.warn(f"Unknown head '{head_name}' — skipping.")
            continue
        head_idx = HEADS[head_name]

        for method in methods:
            done += 1
            print(f"  [{done}/{total}]  {method:<18}  head={head_name}")

            if method == "smoothgrad":
                saliency = smoothgrad(model, image, morph, head_idx,
                                      n_samples=sg_samples, noise_level=sg_noise)
            elif method == "inputxgradient":
                saliency = input_x_gradient(model, image, morph, head_idx)
            elif method == "guidedbp":
                saliency = guided_backprop(model, image, morph, head_idx)
            else:
                raise ValueError(f"Unknown method '{method}'.")

            saliency = _normalize(saliency)
            stem     = f"{case_id}_{head_name}_{method}"
            np.save(os.path.join(output_dir, stem + ".npy"), saliency)
            png_path = os.path.join(output_dir, stem + ".png")
            save_overlay(image, saliency, seg, png_path)
            print(f"             → {png_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="XAI saliency maps for UNet3D")
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--data-dir",   default=DATA_DIR)
    p.add_argument("--case-id",    default=None,
                   help="Single case folder name (omit for all cases)")
    p.add_argument("--out",        default=OUT_DIR)
    p.add_argument("--methods", nargs="+",
                   default=["smoothgrad", "inputxgradient", "guidedbp"],
                   choices=["smoothgrad", "inputxgradient", "guidedbp"])
    p.add_argument("--heads", nargs="+",
                   default=["ED", "NCR", "ET"],
                   choices=list(HEADS.keys()))
    p.add_argument("--sg-samples", type=int,   default=50)
    p.add_argument("--sg-noise",   type=float, default=0.1)
    p.add_argument("--device",     default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Checkpoint : {args.checkpoint}")

    # load model — checkpoint key is "model_state" (see train.py:save_checkpoint)
    model = UNet3D().to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded epoch {ckpt.get('epoch', '?')}  "
          f"val_dice={ckpt.get('val_dice', 'n/a')}\n")

    data_dir = Path(args.data_dir)
    cases    = discover_cases(data_dir, args.case_id)
    print(f"Cases : {len(cases)}\n")

    for case_dir in cases:
        print(f"━━━  {case_dir.name}  ━━━")
        try:
            image, morph, seg = load_case(case_dir, device)
            print(f"  image {tuple(image.shape)}  morph {tuple(morph.shape)}")
        except FileNotFoundError as e:
            print(f"  SKIP — {e}\n")
            continue

        run_xai(
            model      = model,
            image      = image,
            morph      = morph,
            seg        = seg,
            output_dir = args.out,
            case_id    = case_dir.name,
            methods    = args.methods,
            heads      = args.heads,
            sg_samples = args.sg_samples,
            sg_noise   = args.sg_noise,
        )
        print()

    print(f"Done. Outputs in: {args.out}")


if __name__ == "__main__":
    main()
