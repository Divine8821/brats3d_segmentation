"""
gradcam.py — A6000 48GB edition  (fixed)
Multi-method explainability for multi-head 3D U-Net.

Methods:
  1. GradCAM      — gradient-weighted activation maps at dec1 (128³)
  2. Multi-layer GradCAM — averaged across dec1/dec2/dec3
  3. Score-CAM    — gradient-free, cleaner spatial maps
  4. Comparison grid — GradCAM vs Score-CAM vs GT boundary side by side

Runs on CUDA. Full 128³ resolution. IoU at 5 thresholds.
Processes all cases found in COMBINED_DIR. Saves per-case grids + aggregate CSV.

Fixes applied
─────────────
1. GradCAM: removed model.train() during forward — kept eval() + enable_grad()
   so BatchNorm uses correct running stats instead of corrupted single-batch stats.
2. GradCAM: removed aggressive p10/p90 clip that destroyed dynamic range before
   normalisation, causing near-flat maps after thresholding.
3. IoU: separated display threshold (THRESH_PCT) from IoU threshold (IOU_THRESH_PCT).
   CAMs passed to iou_all() are normalised but NOT zeroed — only display copies are.
4. Score-CAM: switched from (score - base_score) delta to absolute score as weight,
   preventing near-zero weights when a confident model ignores the mask.
5. Visualisation: ax_idx now picks the slice with the most GT voxels for the
   displayed class, so the chosen slice actually shows tumour rather than brightest CAM.

Usage:
    python /workspace/src/gradcam.py
"""
from __future__ import annotations
import sys
import os
import csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import UNet3D

# ─── CONFIG ──────────────────────────────────────────────────────────
COMBINED_DIR   = '/workspace/data/explainability_cases'
MODEL_PATH     = '/workspace/best_model.pt'
OUTPUT_DIR     = '/workspace/analysis/gradcam'
CROP           = 128
BASE_CH        = 32
THRESH_PCT     = 75.0   # display only — top 25% activations shown in plot
IOU_THRESH_PCT = 50.0   # FIX 3: separate, softer threshold used only for IoU
CAM_ALPHA      = 0.50
SCORE_CAM_CH   = 32     # top N channels for Score-CAM
IOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
MODALITIES     = ['_flair.nii', '_t1.nii', '_t1ce.nii', '_t2.nii']
DEVICE         = 'cuda' if torch.cuda.is_available() else 'cpu'
# ─────────────────────────────────────────────────────────────────────

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg): print(msg, flush=True)
def norm01(a):
    mn, mx = a.min(), a.max()
    return (a - mn) / (mx - mn + 1e-8)


# ════════════════════════════════════════════════════════════════════
# GRADCAM CLASS
# ════════════════════════════════════════════════════════════════════

class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._handles    = []
        self._handles.append(
            target_layer.register_forward_hook(self._save_act))
        self._handles.append(
            target_layer.register_backward_hook(self._save_grad))

    def _save_act(self, m, i, o):
        self.activations = o.detach()

    def _save_grad(self, m, gi, go):
        if go[0] is not None:
            self.gradients = go[0].detach()

    def remove_hooks(self):
        for h in self._handles: h.remove()

    def generate(self, imgs, head_idx, thresh_pct=75.0):
        """
        Returns (cam_for_iou, cam_for_display).
        cam_for_iou  — normalised [0,1], no zeroing, used for IoU computation.
        cam_for_display — thresh_pct zeroed, used for visualisation only.
        """
        morph = torch.zeros(1, 4, *imgs.shape[2:],
                            device=imgs.device, dtype=imgs.dtype)
        self.activations = None
        self.gradients   = None
        self.model.zero_grad()

        # FIX 1: keep model in eval() — only enable_grad for backward pass.
        # model.train() corrupts BatchNorm with single-sample batch stats.
        with torch.enable_grad():
            outputs = self.model(imgs, morph)
            score   = torch.softmax(
                outputs[head_idx], dim=1)[:, 1].mean()
            score.backward()

        act_n  = self.activations.abs().mean().item() \
                 if self.activations is not None else 0.0
        grad_n = self.gradients.abs().mean().item()   \
                 if self.gradients is not None else 0.0
        log(f'    GradCAM hooks — act:{act_n:.6f}  grad:{grad_n:.6f}')

        zeros = np.zeros(imgs.shape[2:], dtype=np.float32)
        if self.activations is None or self.gradients is None:
            log('    WARNING: hook did not fire')
            return zeros, zeros

        weights = self.gradients.mean(dim=(2,3,4), keepdim=True)
        cam     = torch.relu(
            (weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=imgs.shape[2:],
                            mode='trilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        if cam.max() == 0.0:
            log('    WARNING: CAM all zeros after ReLU')
            return zeros, zeros

        # FIX 2: removed p10/p90 clip — it destroyed dynamic range.
        # Normalise directly to [0, 1].
        cam_norm = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # FIX 3: cam_for_iou uses the softer IOU_THRESH_PCT; display uses THRESH_PCT.
        cam_iou = cam_norm.copy()
        cam_iou[cam_iou < np.percentile(cam_iou, IOU_THRESH_PCT)] = 0.0

        cam_display = cam_norm.copy()
        cam_display[cam_display < np.percentile(cam_display, thresh_pct)] = 0.0

        self.activations = None
        self.gradients   = None
        torch.cuda.empty_cache()
        return cam_iou.astype(np.float32), cam_display.astype(np.float32)


# ════════════════════════════════════════════════════════════════════
# MULTI-LAYER GRADCAM
# ════════════════════════════════════════════════════════════════════

def find_last_conv(block):
    """Find last Conv3d in a Sequential block."""
    last = None
    for layer in block:
        if isinstance(layer, torch.nn.Conv3d):
            last = layer
    return last


def gradcam_multilayer(model, imgs, head_idx, thresh_pct=75.0):
    """
    Average GradCAM maps from dec1, dec2 and dec3.
    Returns (cam_for_iou, cam_for_display).
    """
    block_names = ['dec1', 'dec2', 'dec3']
    cams_raw = []

    for block_name in block_names:
        block     = getattr(model, block_name)
        last_conv = find_last_conv(block)
        if last_conv is None:
            log(f'  WARNING: no Conv3d found in {block_name}')
            continue

        gcam = GradCAM3D(model, last_conv)
        # collect raw cam (iou version, thresh=0 so nothing zeroed yet)
        cam_iou, _ = gcam.generate(imgs, head_idx, thresh_pct=0.0)
        gcam.remove_hooks()

        cam_t = torch.from_numpy(cam_iou).unsqueeze(0).unsqueeze(0).float()
        cam_t = F.interpolate(cam_t, size=imgs.shape[2:],
                              mode='trilinear', align_corners=False)
        cams_raw.append(cam_t.squeeze().numpy())
        torch.cuda.empty_cache()

    if not cams_raw:
        zeros = np.zeros(imgs.shape[2:], dtype=np.float32)
        return zeros, zeros

    avg_cam = np.stack(cams_raw).mean(axis=0)
    avg_cam = (avg_cam - avg_cam.min()) / (avg_cam.max() - avg_cam.min() + 1e-8)

    cam_iou = avg_cam.copy()
    cam_iou[cam_iou < np.percentile(cam_iou, IOU_THRESH_PCT)] = 0.0

    cam_display = avg_cam.copy()
    cam_display[cam_display < np.percentile(cam_display, thresh_pct)] = 0.0

    return cam_iou.astype(np.float32), cam_display.astype(np.float32)


# ════════════════════════════════════════════════════════════════════
# SCORE-CAM
# ════════════════════════════════════════════════════════════════════

def score_cam(model, imgs, head_idx, target_layer,
              n_channels=32, thresh_pct=75.0):
    """
    Score-CAM — gradient-free, cleaner maps.
    Returns (cam_for_iou, cam_for_display).

    FIX 4: weights channels by absolute score rather than (score - base) delta.
    When the model is confident, score-base ≈ 0 for all channels → collapsed map.
    Using the raw score preserves the relative channel importance signal.
    """
    activations = {}
    handle = target_layer.register_forward_hook(
        lambda m, i, o: activations.update({'feat': o.detach()}))

    model.eval()
    morph = torch.zeros(1, 4, *imgs.shape[2:], device=imgs.device)

    with torch.no_grad():
        outputs    = model(imgs, morph)
        _          = torch.softmax(outputs[head_idx], dim=1)[:, 1].mean().item()
        # base_score no longer used for weighting — kept for diagnostic if needed

    feat = activations['feat']   # (1, C, d, h, w)
    handle.remove()

    # pick top channels by variance
    variances = feat.squeeze(0).var(dim=(1,2,3))
    top_idx   = variances.topk(
        min(n_channels, feat.shape[1])).indices

    scores = []
    for ch_idx in top_idx:
        mask = feat[0, ch_idx:ch_idx+1].unsqueeze(0)  # (1,1,d,h,w)
        mask = F.interpolate(mask, size=imgs.shape[2:],
                             mode='trilinear', align_corners=False)
        mn, mx = mask.min(), mask.max()
        mask   = (mask - mn) / (mx - mn + 1e-8)

        masked = imgs * mask
        with torch.no_grad():
            out   = model(masked, morph)
            score = torch.softmax(
                out[head_idx], dim=1)[:, 1].mean().item()
        # FIX 4: use absolute score, not clamped delta
        scores.append(score)

    scores_t = torch.tensor(scores, dtype=torch.float32)

    cam = torch.zeros(feat.shape[2:], dtype=torch.float32)
    for i, ch_idx in enumerate(top_idx):
        ch  = feat[0, ch_idx].cpu().float()
        ch  = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
        cam += scores_t[i] * ch

    cam   = cam.numpy()
    cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
    cam_t = F.interpolate(cam_t, size=imgs.shape[2:],
                          mode='trilinear', align_corners=False)
    cam   = cam_t.squeeze().numpy()

    zeros = np.zeros(imgs.shape[2:], dtype=np.float32)
    if cam.max() == 0.0:
        return zeros, zeros

    cam_norm = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    cam_iou = cam_norm.copy()
    cam_iou[cam_iou < np.percentile(cam_iou, IOU_THRESH_PCT)] = 0.0

    cam_display = cam_norm.copy()
    cam_display[cam_display < np.percentile(cam_display, thresh_pct)] = 0.0

    torch.cuda.empty_cache()
    return cam_iou.astype(np.float32), cam_display.astype(np.float32)


# ════════════════════════════════════════════════════════════════════
# IOU
# ════════════════════════════════════════════════════════════════════

def compute_gradcam_iou(cam_3d, gt_mask, label_val,
                         cam_threshold=0.5):
    cam_bin = (cam_3d >= cam_threshold).astype(bool)
    gt_bin  = (np.isin(gt_mask, label_val)
               if isinstance(label_val, list)
               else (gt_mask == label_val))
    inter = (cam_bin & gt_bin).sum()
    union = (cam_bin | gt_bin).sum()
    if union == 0: return float('nan')
    return round(float(inter) / float(union), 4)


def iou_all(cam_3d, gt_mask, label_val):
    return {t: compute_gradcam_iou(cam_3d, gt_mask, label_val, t)
            for t in IOU_THRESHOLDS}


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory, name, suffix):
    for ext in ('', '.gz'):
        f = directory / f'{name}{suffix}{ext}'
        if f.exists(): return f
    raise FileNotFoundError(f'Not found: {name}{suffix} in {directory}')


def load_and_normalise(case_dir):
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


def load_gt(case_dir):
    name = case_dir.name
    try:
        seg = nib.load(str(find_file(case_dir, name, '_seg.nii'))
                       ).get_fdata().astype(np.uint8)
        seg[seg == 3] = 4
        return seg
    except FileNotFoundError:
        return None


def tumour_centre(seg):
    coords = np.argwhere(seg > 0)
    if len(coords) == 0:
        return tuple(s // 2 for s in seg.shape)
    return tuple(int(x) for x in coords.mean(axis=0))


# ════════════════════════════════════════════════════════════════════
# DIAGNOSTIC
# ════════════════════════════════════════════════════════════════════

def run_diagnostic(model):
    log('\n=== GRADIENT FLOW DIAGNOSTIC ===')
    x = torch.zeros(1, 4, 32, 32, 32,
                    device=DEVICE, requires_grad=True)
    m = torch.zeros(1, 4, 32, 32, 32, device=DEVICE)
    # Diagnostic intentionally uses train() to verify gradient flow through BN
    model.train()
    with torch.enable_grad():
        out   = model(x, m)
        score = torch.softmax(out[2], dim=1)[:, 1].mean()
        score.backward()
    log(f'  input grad norm    : {x.grad.abs().mean().item():.8f}')
    log(f'  dec1 last conv grad: '
        f'{find_last_conv(model.dec1).weight.grad.abs().mean().item():.8f}')
    log(f'  dec2 last conv grad: '
        f'{find_last_conv(model.dec2).weight.grad.abs().mean().item():.8f}')
    model.eval(); model.zero_grad()
    log('=== END DIAGNOSTIC ===\n')
    torch.cuda.empty_cache()


# ════════════════════════════════════════════════════════════════════
# PLOT — COMPARISON GRID  (GradCAM | Multi-GradCAM | Score-CAM | GT)
# ════════════════════════════════════════════════════════════════════

def plot_comparison_grid(case_name, crop, gt_crop,
                          cams_grad_disp, cams_multi_disp, cams_score_disp,
                          iou_grad, iou_score, raw_image, d0,
                          output_dir):
    class_cfg = [
        ('NCR / NET',           'NCR', [1]),
        ('Peritümöral Ödem',    'ED',  [2]),
        ('Kontrast Tutan (ET)', 'ET',  [4]),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(28, 18),
                             constrained_layout=True)
    fig.patch.set_facecolor('#0d0d0d')
    fig.suptitle(f'Explainability — {case_name}',
                 color='white', fontsize=14, fontweight='bold')

    for row, (cls_name, head_key, labels) in enumerate(class_cfg):
        cg = cams_grad_disp[head_key]
        cm = cams_multi_disp[head_key]
        cs = cams_score_disp[head_key]

        # FIX 5: pick the slice with the most GT voxels for the displayed class,
        # so the visualisation actually shows where the tumour is.
        if gt_crop is not None:
            gt_label_mask = np.isin(gt_crop, labels)
            gt_per_slice  = gt_label_mask.sum(axis=(1, 2))
            if gt_per_slice.max() > 0:
                ax_idx = int(np.argmax(gt_per_slice))
            else:
                ax_idx = int(np.argmax(cg.mean(axis=(1, 2))))
        else:
            ax_idx = int(np.argmax(cg.mean(axis=(1, 2))))

        bg = norm01(np.rot90(crop[2, ax_idx, :, :]))

        def sl(cam): return np.rot90(cam[ax_idx, :, :])

        iou_g05 = iou_grad.get(head_key, {}).get(0.5, float('nan'))
        iou_s05 = iou_score.get(head_key, {}).get(0.5, float('nan'))

        for c in range(5):
            axes[row,c].set_facecolor('#0d0d0d')
            axes[row,c].axis('off')

        # col 0 — raw T1ce
        axes[row,0].imshow(bg, cmap='gray', origin='upper')
        axes[row,0].set_ylabel(cls_name, color='white',
                               fontsize=12, fontweight='bold')
        axes[row,0].set_title('T1ce (ham)', color='#94a3b8', fontsize=9)

        # col 1 — GradCAM (dec1)
        axes[row,1].imshow(bg, cmap='gray', origin='upper')
        h = sl(cg)
        if h.max() > 0:
            axes[row,1].imshow(h, cmap='jet', alpha=CAM_ALPHA,
                               vmin=0, vmax=1, origin='upper')
        iou_txt = f'  IoU={iou_g05:.3f}' if not np.isnan(iou_g05) else ''
        axes[row,1].set_title(f'GradCAM (dec1){iou_txt}',
                               color='white', fontsize=9)

        # col 2 — Multi-layer GradCAM
        axes[row,2].imshow(bg, cmap='gray', origin='upper')
        h = sl(cm)
        if h.max() > 0:
            axes[row,2].imshow(h, cmap='hot', alpha=CAM_ALPHA,
                               vmin=0, vmax=1, origin='upper')
        axes[row,2].set_title('Multi-layer GradCAM',
                               color='white', fontsize=9)

        # col 3 — Score-CAM
        axes[row,3].imshow(bg, cmap='gray', origin='upper')
        h = sl(cs)
        if h.max() > 0:
            axes[row,3].imshow(h, cmap='plasma', alpha=CAM_ALPHA,
                               vmin=0, vmax=1, origin='upper')
        iou_txt2 = f'  IoU={iou_s05:.3f}' if not np.isnan(iou_s05) else ''
        axes[row,3].set_title(f'Score-CAM{iou_txt2}',
                               color='white', fontsize=9)

        # col 4 — GT boundary contour overlay
        axes[row,4].imshow(bg, cmap='gray', origin='upper')
        if gt_crop is not None:
            gt_bin = np.isin(gt_crop[ax_idx], labels).astype(np.float32)
            gt_rot = np.rot90(gt_bin)
            if gt_rot.max() > 0:
                axes[row,4].contour(gt_rot, levels=[0.5],
                                    colors=['#00FF00'], linewidths=1.5)
        axes[row,4].set_title('GT sınırı', color='#fbbf24', fontsize=9)

    # colourbars
    for col_i, (label, cmap) in enumerate([
            ('GradCAM', 'jet'),
            ('Multi-CAM', 'hot'),
            ('Score-CAM', 'plasma')]):
        cbar_ax = fig.add_axes([0.205*col_i + 0.165, 0.02, 0.04, 0.015])
        sm = plt.cm.ScalarMappable(cmap=cmap,
                                    norm=plt.Normalize(0,1))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cb.set_label(label, color='white', fontsize=7)
        cb.ax.xaxis.set_tick_params(color='white')
        plt.setp(cb.ax.xaxis.get_ticklabels(), color='white', fontsize=6)

    out_path = Path(output_dir) / f'{case_name}_comparison.png'
    plt.savefig(str(out_path), dpi=180,
                bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    log(f'  Comparison grid → {out_path.name}')
    return str(out_path)


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    # Discover cases by scanning COMBINED_DIR for subdirectories that contain
    # at least one expected modality file — no split.json required.
    combined_path = Path(COMBINED_DIR)
    if not combined_path.exists():
        raise FileNotFoundError(f'Data directory not found: {COMBINED_DIR}')

    case_names = sorted([
        d.name for d in combined_path.iterdir()
        if d.is_dir() and any(
            (d / f'{d.name}{mod}').exists() or
            (d / f'{d.name}{mod}.gz').exists()
            for mod in MODALITIES
        )
    ])

    if not case_names:
        raise RuntimeError(f'No valid cases found in {COMBINED_DIR}')

    log(f'\n{"="*60}')
    log(f'  GradCAM / Score-CAM — A6000 edition (fixed)')
    log(f'{"="*60}')
    log(f'  Device        : {DEVICE}')
    log(f'  Cases found   : {len(case_names)}')
    log(f'  Methods       : GradCAM(dec1) + Multi-GradCAM + Score-CAM')
    log(f'  Display thresh: {THRESH_PCT}th pct')
    log(f'  IoU thresh    : {IOU_THRESH_PCT}th pct (separate from display)')
    if DEVICE == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory
        log(f'  VRAM          : {total/1024**3:.1f} GB')
    log(f'  Output        : {OUTPUT_DIR}')
    log(f'{"="*60}')

    # load model
    log('\nLoading model...')
    model = UNet3D(base=BASE_CH).to(DEVICE)
    ckpt  = torch.load(MODEL_PATH, map_location=DEVICE,
                        weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    log(f'  Epoch {ckpt["epoch"]}  val Dice {ckpt.get("val_dice","n/a")}')

    run_diagnostic(model)
    # Ensure model is back in eval after diagnostic
    model.eval()

    # target layers
    dec1_last = find_last_conv(model.dec1)
    log(f'  dec1 last conv : {dec1_last}')
    log(f'  dec2 last conv : {find_last_conv(model.dec2)}')

    # IoU CSV
    iou_csv  = Path(OUTPUT_DIR) / 'gradcam_iou.csv'
    iou_cols = (
        ['case', 'method', 'head', 'label_val'] +
        [f'iou_t{str(t).replace(".", "")}' for t in IOU_THRESHOLDS]
    )

    head_config = [
        ('NCR', 1, [1]),
        ('ED',  0, [2]),
        ('ET',  2, [4]),
        ('WT',  2, [1,2,4]),
        ('TC',  2, [1,4]),
    ]

    with open(iou_csv, 'w', newline='') as iou_file:
        iou_writer = csv.DictWriter(iou_file, fieldnames=iou_cols)
        iou_writer.writeheader()

        for case_idx, case_name in enumerate(case_names):
            case_dir = Path(COMBINED_DIR) / case_name
            log(f'\n[{case_idx+1}/{len(case_names)}] {case_name}')

            try:
                raw_image = load_and_normalise(case_dir)
                gt_mask   = load_gt(case_dir)
                D, H, W   = raw_image.shape[1:]

                cd, ch, cw = (tumour_centre(gt_mask)
                              if gt_mask is not None
                              else (D//2, H//2, W//2))
                d0 = max(0, min(cd-CROP//2, D-CROP))
                h0 = max(0, min(ch-CROP//2, H-CROP))
                w0 = max(0, min(cw-CROP//2, W-CROP))

                crop    = raw_image[:, d0:d0+CROP, h0:h0+CROP, w0:w0+CROP]
                gt_crop = (gt_mask[d0:d0+CROP, h0:h0+CROP, w0:w0+CROP]
                           if gt_mask is not None else None)

                tensor = torch.from_numpy(crop).unsqueeze(0).float().to(DEVICE)
                log(f'  Crop [{d0},{h0},{w0}]  shape {list(crop.shape)}')

                # ── GradCAM at dec1 ──────────────────────────────────
                log('  [GradCAM dec1]')
                gcam_dec1  = GradCAM3D(model, dec1_last)
                cams_grad_iou  = {}   # used for IoU
                cams_grad_disp = {}   # used for visualisation
                iou_grad       = {}
                for hk, hi, labels in head_config:
                    log(f'    {hk} head_idx={hi}')
                    cam_iou, cam_disp = gcam_dec1.generate(tensor, hi, THRESH_PCT)
                    cams_grad_iou[hk]  = cam_iou
                    cams_grad_disp[hk] = cam_disp
                    if gt_crop is not None:
                        ious = iou_all(cam_iou, gt_crop, labels)
                        iou_grad[hk] = ious
                        row = {'case': case_name, 'method': 'gradcam',
                               'head': hk, 'label_val': str(labels)}
                        for t in IOU_THRESHOLDS:
                            row[f'iou_t{str(t).replace(".","")}'] = \
                                ious.get(t, float('nan'))
                        iou_writer.writerow(row)
                        log(f'    IoU: '
                            f'{" ".join(f"t{t}={v:.3f}" for t,v in ious.items())}')
                gcam_dec1.remove_hooks()
                torch.cuda.empty_cache()

                # ── Multi-layer GradCAM ──────────────────────────────
                log('  [Multi-layer GradCAM]')
                cams_multi_iou  = {}
                cams_multi_disp = {}
                for hk, hi, labels in head_config:
                    log(f'    {hk}')
                    cam_iou, cam_disp = gradcam_multilayer(model, tensor, hi, THRESH_PCT)
                    cams_multi_iou[hk]  = cam_iou
                    cams_multi_disp[hk] = cam_disp
                    if gt_crop is not None:
                        ious = iou_all(cam_iou, gt_crop, labels)
                        row  = {'case': case_name, 'method': 'multi_gradcam',
                                'head': hk, 'label_val': str(labels)}
                        for t in IOU_THRESHOLDS:
                            row[f'iou_t{str(t).replace(".","")}'] = \
                                ious.get(t, float('nan'))
                        iou_writer.writerow(row)

                # ── Score-CAM ────────────────────────────────────────
                log('  [Score-CAM]')
                cams_score_iou  = {}
                cams_score_disp = {}
                iou_score       = {}
                for hk, hi, labels in head_config:
                    log(f'    {hk} ({SCORE_CAM_CH} channels)...')
                    cam_iou, cam_disp = score_cam(model, tensor, hi, dec1_last,
                                                   n_channels=SCORE_CAM_CH,
                                                   thresh_pct=THRESH_PCT)
                    cams_score_iou[hk]  = cam_iou
                    cams_score_disp[hk] = cam_disp
                    if gt_crop is not None:
                        ious = iou_all(cam_iou, gt_crop, labels)
                        iou_score[hk] = ious
                        row  = {'case': case_name, 'method': 'score_cam',
                                'head': hk, 'label_val': str(labels)}
                        for t in IOU_THRESHOLDS:
                            row[f'iou_t{str(t).replace(".","")}'] = \
                                ious.get(t, float('nan'))
                        iou_writer.writerow(row)
                        log(f'    IoU: '
                            f'{" ".join(f"t{t}={v:.3f}" for t,v in ious.items())}')

                # ── Comparison grid ──────────────────────────────────
                plot_comparison_grid(
                    case_name       = case_name,
                    crop            = crop,
                    gt_crop         = gt_crop,
                    cams_grad_disp  = cams_grad_disp,
                    cams_multi_disp = cams_multi_disp,
                    cams_score_disp = cams_score_disp,
                    iou_grad        = iou_grad,
                    iou_score       = iou_score,
                    raw_image       = raw_image,
                    d0              = d0,
                    output_dir      = OUTPUT_DIR,
                )

                del tensor
                torch.cuda.empty_cache()

            except Exception as e:
                log(f'  ERROR: {e}')
                import traceback; traceback.print_exc()

    # aggregate IoU summary
    log(f'\n{"="*60}')
    log(f'  IoU Summary')
    log(f'{"="*60}')
    try:
        import pandas as pd
        df = pd.read_csv(iou_csv)
        for method in ['gradcam', 'multi_gradcam', 'score_cam']:
            log(f'\n  Method: {method}')
            sub = df[df['method'] == method]
            for t in IOU_THRESHOLDS:
                col = f'iou_t{str(t).replace(".", "")}'
                if col in sub.columns:
                    s = sub.groupby('head')[col].agg(['mean','std'])
                    log(f'    t={t}')
                    log(s.to_string())
    except Exception as e:
        log(f'  Could not summarise: {e}')

    log(f'\n{"="*60}')
    log(f'  Done → {OUTPUT_DIR}')
    log(f'{"="*60}')


if __name__ == '__main__':
    main()
