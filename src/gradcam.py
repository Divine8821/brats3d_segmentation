"""
gradcam.py
GradCAM explainability for multi-head 3D U-Net.
Hooks into bottleneck layer — strongest gradient signal.
Produces 3x4 grid: one row per tumour class, 4 views per row.

Usage:
    python src/gradcam.py
"""
from __future__ import annotations
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F

from model import UNet3D

# ─── CONFIG ──────────────────────────────────────────────────────────
COMBINED_DIR = "/workspace/data/combined"
SPLIT_JSON   = "/workspace/data/split.json"
MODEL_PATH   = "/workspace/checkpoints/best_model.pt"
OUTPUT_DIR   = "/workspace/analysis/multihead3/gradcam"
SPLIT        = "val"
CASE_INDEX   = 0        # which test case to run GradCAM on
CROP         = 128       # spatial crop size — fits in VRAM on CPU
BASE_CH      = 32
MODALITIES   = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]
# ─────────────────────────────────────────────────────────────────────

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════════════
# GRADCAM CLASS
# ════════════════════════════════════════════════════════════════════

class GradCAM3D:
    """
    GradCAM for 3D U-Net multi-head model.
    Hooks into bottleneck — strongest, most class-discriminative gradients.
    Runs on CPU to avoid VRAM pressure during gradient computation.
    """

    def __init__(self, model: torch.nn.Module,
                 target_layer: torch.nn.Module):
        self.model       = model
        self.gradients   = None
        self.activations = None

        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach())
        )
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach())
        )

    def generate(self, imgs:         torch.Tensor,
                       head_idx:     int,
                       thresh_pct:   float = 70.0) -> np.ndarray:
        """
        Compute GradCAM for one binary head.
        head_idx: 0=ED, 1=NCR, 2=ET
        imgs    : (1, 4, D, H, W) on CPU
        Returns : (D, H, W) float32 in [0,1], thresholded
        """
        morph = torch.zeros(1, 4, *imgs.shape[2:], dtype=imgs.dtype)

        self.model.zero_grad()
        self.model.train()   # enable gradients

        # forward — training mode gives 6 outputs
        outputs = self.model(imgs, morph)
        # outputs: (ed_main, ncr_main, et_main, ed_aux, ncr_aux, et_aux)
        # use main heads only: indices 0, 1, 2
        head_output = outputs[head_idx]
        score       = head_output[:, 1].sum()  # positive class score
        score.backward()

        self.model.eval()

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam     = torch.relu(
            (weights * self.activations).sum(dim=1, keepdim=True)
        )
        cam = F.interpolate(
            cam, size=imgs.shape[2:],
            mode="trilinear", align_corners=False,
        )
        cam = cam.squeeze().detach().numpy()

        # clip outliers then normalise to [0, 1]
        p10, p90 = np.percentile(cam, 10), np.percentile(cam, 90)
        cam      = np.clip(cam, p10, p90)
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # threshold — show only top activations
        cam[cam < np.percentile(cam, thresh_pct)] = 0

        self.activations = None
        self.gradients   = None
        return cam


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory: Path, name: str, suffix: str) -> Path:
    for ext in ("", ".gz"):
        f = directory / f"{name}{suffix}{ext}"
        if f.exists():
            return f
    raise FileNotFoundError(f"Not found: {name}{suffix} in {directory}")


def load_and_normalise(case_dir: Path) -> np.ndarray:
    """Load + z-score normalise 4 modalities. Returns (4, D, H, W)."""
    name = case_dir.name
    vols = []
    for mod in MODALITIES:
        vol  = nib.load(str(find_file(case_dir, name, mod))
                        ).get_fdata(dtype=np.float32)
        mask = vol > 0
        if mask.sum() > 0:
            vol[mask] -= vol[mask].mean()
            vol[mask] /= vol[mask].std() + 1e-8
        vols.append(vol)
    return np.stack(vols, axis=0)


def tumour_centre(seg: np.ndarray) -> tuple[int, int, int]:
    """Return centre of mass of tumour mask."""
    coords = np.argwhere(seg > 0)
    if len(coords) == 0:
        return tuple(s // 2 for s in seg.shape)
    return tuple(int(x) for x in coords.mean(axis=0))


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    import json

    with open(SPLIT_JSON) as f:
        split_data = json.load(f)

    case_names = split_data[SPLIT]
    if CASE_INDEX >= len(case_names):
        print(f"CASE_INDEX {CASE_INDEX} out of range "
              f"({len(case_names)} cases in {SPLIT})")
        return

    case_name = case_names[CASE_INDEX]
    case_dir  = Path(COMBINED_DIR) / case_name
    print(f"Case     : {case_name}")
    print(f"Crop     : {CROP}³")
    print(f"Output   : {OUTPUT_DIR}")

    # ── load image ────────────────────────────────────────────────────
    raw_image = load_and_normalise(case_dir)   # (4, D, H, W)
    D, H, W   = raw_image.shape[1:]

    # ── find tumour centre from seg if available ──────────────────────
    try:
        seg_path = find_file(case_dir, case_name, "_seg.nii")
        seg      = nib.load(str(seg_path)).get_fdata().astype(np.uint8)
        cd, ch, cw = tumour_centre(seg)
        print(f"Tumour centroid: [{cd}, {ch}, {cw}]")
    except FileNotFoundError:
        cd, ch, cw = D // 2, H // 2, W // 2
        print("No seg found — using volume centre")

    # ── centre crop ───────────────────────────────────────────────────
    d0 = max(0, min(cd - CROP // 2, D - CROP))
    h0 = max(0, min(ch - CROP // 2, H - CROP))
    w0 = max(0, min(cw - CROP // 2, W - CROP))
    crop = raw_image[:, d0:d0+CROP, h0:h0+CROP, w0:w0+CROP]
    print(f"Crop origin: [{d0},{h0},{w0}]  shape: {crop.shape}")

    # ── load model on CPU ─────────────────────────────────────────────
    print("\nLoading model on CPU for GradCAM...")
    model_cpu = UNet3D(base=BASE_CH)
    ckpt      = torch.load(MODEL_PATH, map_location="cpu",
                            weights_only=False)
    model_cpu.load_state_dict(ckpt["model_state"])
    model_cpu.eval()
    print(f"Checkpoint epoch : {ckpt['epoch']}  "
          f"val Dice: {ckpt.get('val_dice', 'n/a')}")

    gcam       = GradCAM3D(model_cpu, model_cpu.dec2)
    tensor_cpu = torch.from_numpy(crop).unsqueeze(0).float()

    # ── generate CAMs for all 3 heads ─────────────────────────────────
    class_names = ["NCR/NET", "Ödem", "Kontrast Tutan (ET)"]
    head_order  = [1, 0, 2]   # NCR=head1, ED=head0, ET=head2

    cams = {}
    for cls_name, head_idx in zip(class_names, head_order):
        print(f"  Generating CAM: {cls_name} (head {head_idx})...")
        cams[cls_name] = gcam.generate(tensor_cpu, head_idx)

    # ── plot 3×4 grid ─────────────────────────────────────────────────
    # rows: NCR / Edema / ET
    # cols: T1ce raw | Axial overlay | Coronal overlay | Full axial slice
    fig, axes = plt.subplots(3, 4, figsize=(22, 16), 
                            constrained_layout=True)
    fig.patch.set_facecolor("#0d0d0d")
    fig.suptitle(f"GradCAM — {case_name}",
                 color="white", fontsize=14, fontweight="bold")

    for row, cls_name in enumerate(class_names):
        cam = cams[cls_name]

        # best slice per anatomical view
        ax_idx  = int(np.argmax(cam.mean(axis=(1, 2))))
        cor_idx = int(np.argmax(cam.mean(axis=(0, 2))))

        bg_ax  = np.rot90(crop[2, ax_idx,  :, :      ])
        bg_cor = np.rot90(crop[2, :,        cor_idx, :])

        heat_ax  = np.rot90(cam[ax_idx, :,   :        ])
        heat_cor = np.rot90(cam[:,       cor_idx, :    ])

        def norm(a):
            mn, mx = a.min(), a.max()
            return (a - mn) / (mx - mn + 1e-8)

        # col 0 — raw T1ce axial (no heatmap)
        axes[row, 0].set_facecolor("#0d0d0d")
        axes[row, 0].imshow(norm(bg_ax), cmap="gray", origin="upper")
        axes[row, 0].set_title("T1ce (ham)", color="#94a3b8",
                               fontsize=9)
        axes[row, 0].set_ylabel(cls_name, color="white",
                                fontsize=11, fontweight="bold")
        axes[row, 0].axis("off")

        # col 1 — axial heatmap overlay
        axes[row, 1].set_facecolor("#0d0d0d")
        axes[row, 1].imshow(norm(bg_ax), cmap="gray", origin="upper")
        if heat_ax.max() > 0:
            axes[row, 1].imshow(heat_ax, cmap="jet", alpha=0.55,
                                vmin=0, vmax=1.0, origin="upper")
        axes[row, 1].set_title("Aksiyal", color="white", fontsize=10)
        axes[row, 1].axis("off")

        # col 2 — coronal heatmap overlay
        axes[row, 2].set_facecolor("#0d0d0d")
        axes[row, 2].imshow(norm(bg_cor), cmap="gray", origin="upper")
        if heat_cor.max() > 0:
            axes[row, 2].imshow(heat_cor, cmap="jet", alpha=0.55,
                                vmin=0, vmax=1.0, origin="upper")
        axes[row, 2].set_title("Koronal", color="white", fontsize=10)
        axes[row, 2].axis("off")

        # col 3 — full axial slice for anatomical context
        full_sl = raw_image[2, d0 + ax_idx, :, :]
        axes[row, 3].set_facecolor("#0d0d0d")
        axes[row, 3].imshow(np.rot90(norm(full_sl)),
                            cmap="gray", origin="upper")
        axes[row, 3].set_title("Tam Dilim\n(anatomik bağlam)",
                               color="#fbbf24", fontsize=9)
        axes[row, 3].axis("off")

    # colourbar
    cbar_ax = fig.add_axes([0.93, 0.11, 0.012, 0.75])
    sm      = plt.cm.ScalarMappable(
        cmap="jet", norm=plt.Normalize(vmin=0, vmax=1)
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("GradCAM Aktivasyonu", color="white",
                   fontsize=10, rotation=270, labelpad=15)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    fig.subplots_adjust(left=0.05, right=0.90,
                    top=0.94, bottom=0.02,
                    hspace=0.08, wspace=0.05)

    out_path = Path(OUTPUT_DIR) / f"{case_name}_gradcam.png"
    plt.savefig(str(out_path), dpi=200,
                bbox_inches="tight", facecolor="#0d0d0d")
    plt.close()
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()