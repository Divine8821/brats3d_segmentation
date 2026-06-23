"""
gradcam.py — A6000 48GB edition  (fixed v3)
Multi-method explainability for multi-head 3D U-Net.

Methods:
  1. Multi-layer GradCAM — depth-weighted average across bottleneck/dec1/dec2/dec3
  2. Comparison grid     — CAM overlay vs GT boundary side by side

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
6. GradCAM target moved from dec1 last conv → bottleneck last conv: dec1 gradients
   were too diffuse (large receptive field) to localise NCR/ET/TC. Bottleneck is the
   network's tightest spatial bottleneck — gradients are sharpest there.
7. Score-CAM: score weights are min-subtracted then rescaled before channel weighting.
   Prevents flat maps when a confident model produces near-identical scores per channel.
8. GradCAM: bottleneck conv re-added as a 4th averaged layer alongside dec1/dec2/dec3.
   It contributes a coarse, well-localised "where is the lesion overall" signal that
   the decoder layers alone don't fully capture.
9. GradCAM: multi-layer combination switched from a plain mean to exponential
   depth-weighting (weight = LAYER_WEIGHT_BASE ** depth_index, depth increasing from
   bottleneck → dec3). dec3 — closest to the output, finest spatial detail — now
   dominates the average; bottleneck — coarsest, most diffuse — contributes least.
10. WT (whole tumour) now uses a dedicated score function that weights the softmax
    channel-1 probability map by the GT whole-tumour mask (gt_mask > 0), instead of
    the plain channel-1 mean. WT borrows head_idx=2 from ET/TC rather than owning its
    own head, so the un-weighted mean score doesn't actually target WT voxels.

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
COMBINED_DIR   = '/workspace/data'
MODEL_PATH     = '/workspace/checkpoints/best_model.pt'
OUTPUT_DIR     = '/workspace/analysis/gradcam2'
CROP           = 128
BASE_CH        = 32
THRESH_PCT     = 75.0   # display only — top 25% activations shown in plot
IOU_THRESH_PCT = 50.0   # FIX 3: separate, softer threshold used only for IoU
CAM_ALPHA      = 0.50
IOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
MODALITIES     = ['_flair.nii', '_t1.nii', '_t1ce.nii', '_t2.nii']
DEVICE         = 'cuda' if torch.cuda.is_available() else 'cpu'

# FIX 8/9: layer list for multi-layer GradCAM, ordered shallow→deep (depth index
# increases toward the output). Weight grows exponentially with depth index, so
# dec3 (index 3) dominates and bottleneck (index 0) contributes least.
LAYER_DEPTH_ORDER = ['bottleneck', 'dec1', 'dec2', 'dec3']
LAYER_WEIGHT_BASE = 2.0   # weight(layer) = LAYER_WEIGHT_BASE ** depth_index
# ─────────────────────────────────────────────────────────────────────

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg): print(msg, flush=True)
def norm01(a):
    mn, mx = a.min(), a.max()
    return (a - mn) / (mx - mn + 1e-8)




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



def _gradcam_single(model, imgs, head_idx, target_layer, score_fn=None):
    """Run one GradCAM forward+backward on target_layer. Returns raw CAM numpy array.

    score_fn, if given, receives (outputs, head_idx) and must return a scalar
    tensor to call .backward() on. Defaults to mean softmax channel-1 score
    (FIX 10: WT passes its own score_fn instead of relying on this default).
    """
    state   = {}
    handles = [
        target_layer.register_forward_hook(
            lambda m, i, o: state.update({'act': o.detach()})),
        target_layer.register_backward_hook(
            lambda m, gi, go: state.update({'grad': go[0].detach()})
            if go[0] is not None else None),
    ]
    morph = torch.zeros(1, 4, *imgs.shape[2:], device=imgs.device, dtype=imgs.dtype)
    model.zero_grad()
    with torch.enable_grad():
        outputs = model(imgs, morph)
        if score_fn is not None:
            score = score_fn(outputs, head_idx)
        else:
            score = torch.softmax(outputs[head_idx], dim=1)[:, 1].mean()
        score.backward()
    for h in handles:
        h.remove()

    if 'act' not in state or 'grad' not in state:
        return np.zeros(imgs.shape[2:], dtype=np.float32)

    weights = state['grad'].mean(dim=(2, 3, 4), keepdim=True)
    cam     = torch.relu((weights * state['act']).sum(dim=1, keepdim=True))
    cam     = F.interpolate(cam, size=imgs.shape[2:],
                            mode='trilinear', align_corners=False)
    cam     = cam.squeeze().detach().cpu().numpy()
    if cam.max() == 0.0:
        return cam.astype(np.float32)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    model.zero_grad()
    torch.cuda.empty_cache()
    return cam.astype(np.float32)


def make_wt_score_fn(gt_mask_tensor):
    """FIX 10: dedicated score function for WT (whole tumour).

    WT borrows head_idx=2 — the same raw output used for ET/TC — rather than
    having its own head, so the plain "softmax channel-1, mean over the whole
    volume" score doesn't actually target whole-tumour voxels specifically.
    Instead, weight the channel-1 probability map by the GT whole-tumour mask
    (gt_mask > 0) so the backward pass is driven by activity inside the real
    WT region.

    Falls back to a plain mean if no GT mask is available (e.g. inference with
    no ground truth), so this still degrades gracefully.
    """
    def score_fn(outputs, head_idx):
        probs = torch.softmax(outputs[head_idx], dim=1)[:, 1]  # (B, D, H, W)
        if gt_mask_tensor is None or gt_mask_tensor.sum() == 0:
            return probs.mean()
        mask = gt_mask_tensor
        if mask.shape != probs.shape[1:]:
            mask = F.interpolate(
                mask.unsqueeze(0).unsqueeze(0).float(),
                size=probs.shape[1:], mode='nearest'
            ).squeeze(0).squeeze(0)
        mask = mask.unsqueeze(0)  # (1, D, H, W) — broadcasts against batch=1
        return (probs * mask).sum() / (mask.sum() + 1e-8)
    return score_fn


def gradcam_multilayer(model, imgs, head_idx, thresh_pct=75.0, score_fn=None):
    """
    Depth-weighted average of GradCAM maps from bottleneck, dec1, dec2 and dec3.

    FIX 8: bottleneck is back in the layer list — it supplies a coarse but
    tightly-bottlenecked localisation signal that complements the decoder layers.
    FIX 9: layers are combined with exponential depth-weighting instead of a
    plain mean — weight = LAYER_WEIGHT_BASE ** depth_index, so dec3 (finest,
    closest to the output) dominates and bottleneck (coarsest) contributes least.

    score_fn lets callers override the default channel-1-mean score (see
    make_wt_score_fn for WT's dedicated version).

    Returns (cam_for_iou, cam_for_display).
    """
    cams_raw    = []
    raw_weights = []

    for depth_idx, block_name in enumerate(LAYER_DEPTH_ORDER):
        block = getattr(model, block_name, None)
        if block is None:
            log(f'  WARNING: model has no block "{block_name}" '
                f'(check attribute name if this is unexpected)')
            continue
        last_conv = find_last_conv(block)
        if last_conv is None:
            log(f'  WARNING: no Conv3d found in {block_name}')
            continue

        cam = _gradcam_single(model, imgs, head_idx, last_conv, score_fn=score_fn)

        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_t = F.interpolate(cam_t, size=imgs.shape[2:],
                              mode='trilinear', align_corners=False)
        cams_raw.append(cam_t.squeeze().numpy())
        raw_weights.append(LAYER_WEIGHT_BASE ** depth_idx)
        torch.cuda.empty_cache()

    if not cams_raw:
        zeros = np.zeros(imgs.shape[2:], dtype=np.float32)
        return zeros, zeros

    weights = np.array(raw_weights, dtype=np.float32)
    weights /= weights.sum()
    stacked = np.stack(cams_raw)                                  # (L, D, H, W)
    avg_cam = np.tensordot(weights, stacked, axes=([0], [0]))      # (D, H, W)
    avg_cam = (avg_cam - avg_cam.min()) / (avg_cam.max() - avg_cam.min() + 1e-8)

    cam_iou = avg_cam.copy()
    cam_iou[cam_iou < np.percentile(cam_iou, IOU_THRESH_PCT)] = 0.0

    cam_display = avg_cam.copy()
    cam_display[cam_display < np.percentile(cam_display, thresh_pct)] = 0.0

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
                          cams_multi_disp, iou_multi,
                          raw_image, d0, output_dir):
    class_cfg = [
        ('NCR / NET',           'NCR', [1]),
        ('Peritümöral Ödem',    'ED',  [2]),
        ('Kontrast Tutan (ET)', 'ET',  [4]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(18, 18),
                             constrained_layout=True)
    fig.patch.set_facecolor('#0d0d0d')
    fig.suptitle(f'Multi-layer GradCAM — {case_name}',
                 color='white', fontsize=14, fontweight='bold')

    for row, (cls_name, head_key, labels) in enumerate(class_cfg):
        cm = cams_multi_disp[head_key]

        # Pick slice with most GT voxels for this class
        if gt_crop is not None:
            gt_label_mask = np.isin(gt_crop, labels)
            gt_per_slice  = gt_label_mask.sum(axis=(1, 2))
            ax_idx = int(np.argmax(gt_per_slice)) if gt_per_slice.max() > 0                      else int(np.argmax(cm.mean(axis=(1, 2))))
        else:
            ax_idx = int(np.argmax(cm.mean(axis=(1, 2))))

        bg = norm01(np.rot90(crop[2, ax_idx, :, :]))

        def sl(cam): return np.rot90(cam[ax_idx, :, :])

        iou_m05 = iou_multi.get(head_key, {}).get(0.5, float('nan'))

        for c in range(3):
            axes[row,c].set_facecolor('#0d0d0d')
            axes[row,c].axis('off')

        # col 0 — raw T1ce
        axes[row,0].imshow(bg, cmap='gray', origin='upper')
        axes[row,0].set_ylabel(cls_name, color='white',
                               fontsize=12, fontweight='bold')
        axes[row,0].set_title('T1ce', color='#94a3b8', fontsize=9)

        # col 1 — Multi-layer GradCAM
        axes[row,1].imshow(bg, cmap='gray', origin='upper')
        h = sl(cm)
        if h.max() > 0:
            axes[row,1].imshow(h, cmap='hot', alpha=CAM_ALPHA,
                               vmin=0, vmax=1, origin='upper')
        iou_txt = f'  IoU={iou_m05:.3f}' if not np.isnan(iou_m05) else ''
        axes[row,1].set_title(f'Multi-layer GradCAM{iou_txt}',
                               color='white', fontsize=9)

        # col 2 — GT boundary contour overlay
        axes[row,2].imshow(bg, cmap='gray', origin='upper')
        if gt_crop is not None:
            gt_bin = np.isin(gt_crop[ax_idx], labels).astype(np.float32)
            gt_rot = np.rot90(gt_bin)
            if gt_rot.max() > 0:
                axes[row,2].contour(gt_rot, levels=[0.5],
                                    colors=['#00FF00'], linewidths=1.5)
        axes[row,2].set_title('GT sınırı', color='#fbbf24', fontsize=9)

    # colourbar for Multi-GradCAM
    cbar_ax = fig.add_axes([0.38, 0.02, 0.04, 0.015])
    sm = plt.cm.ScalarMappable(cmap='hot', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cb.set_label('Multi-GradCAM', color='white', fontsize=7)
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
    log(f'  Methods       : Multi-layer GradCAM '
        f'({"→".join(LAYER_DEPTH_ORDER)}, depth-weighted, base={LAYER_WEIGHT_BASE})')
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
    log(f'  dec2 last conv : {find_last_conv(model.dec2)}')
    bottleneck_block = getattr(model, 'bottleneck', None)
    if bottleneck_block is not None:
        log(f'  bottleneck last conv : {find_last_conv(bottleneck_block)}')
    else:
        log(f'  WARNING: model has no "bottleneck" attribute — '
            f'multi-layer GradCAM will fall back to dec1/dec2/dec3 only')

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

                # FIX 10: WT-specific GT mask tensor, used only by WT's score_fn
                gt_tensor = (torch.from_numpy((gt_crop > 0).astype(np.float32))
                                  .to(DEVICE)
                             if gt_crop is not None else None)

                # ── Multi-layer GradCAM ──────────────────────────────
                log('  [Multi-layer GradCAM]')
                cams_multi_iou  = {}
                cams_multi_disp = {}
                iou_multi       = {}
                for hk, hi, labels in head_config:
                    log(f'    {hk}')
                    score_fn = make_wt_score_fn(gt_tensor) if hk == 'WT' else None
                    cam_iou, cam_disp = gradcam_multilayer(
                        model, tensor, hi, THRESH_PCT, score_fn=score_fn)
                    cams_multi_iou[hk]  = cam_iou
                    cams_multi_disp[hk] = cam_disp
                    if gt_crop is not None:
                        ious = iou_all(cam_iou, gt_crop, labels)
                        iou_multi[hk] = ious
                        row  = {'case': case_name, 'method': 'multi_gradcam',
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
                    cams_multi_disp = cams_multi_disp,
                    iou_multi       = iou_multi,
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
        for method in ['multi_gradcam']:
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
