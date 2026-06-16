"""
integrated_gradients.py
Integrated Gradients for multi-head 3D U-Net — A6000 48GB edition.
Runs on CUDA, full 128³ resolution, no downsampling needed.

Changes from CPU version:
  - IG_DEVICE  = 'cuda'
  - DOWNSAMPLE = False   (full 128³ fits in 48 GB VRAM)
  - N_CASES    = 30
  - N_STEPS    = 50
  - COMBINED   = '/workspace/data/explainability_cases'
  - torch.cuda.empty_cache() called after every step
"""
from __future__ import annotations
import sys
import json
import csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import zoom as ndimage_zoom

from model import UNet3D

# ─── CONFIG ──────────────────────────────────────────────────────────
MODEL_PATH   = '/workspace/best_model.pt'
COMBINED     = '/workspace/data/explainability_cases'
SPLIT_JSON   = '/workspace/split.json'
OUT_DIR      = '/workspace/analysis/ig'

N_CASES      = 30
N_STEPS      = 50
DOWNSAMPLE   = False   # 48 GB VRAM — full 128³ fits
DOWNSAMPLE_F = 0.5     # unused when DOWNSAMPLE=False

IG_DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'

BASE_CH      = 32
MODALITIES   = ['FLAIR', 'T1', 'T1ce', 'T2']
HEADS        = ['NCR', 'ED', 'ET']
HEAD_IDX     = {'NCR': 1, 'ED': 0, 'ET': 2}
# ─────────────────────────────────────────────────────────────────────

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory, name, suffix):
    for ext in ('', '.gz'):
        f = directory / f'{name}{suffix}{ext}'
        if f.exists():
            return f
    raise FileNotFoundError(
        f'Cannot find {name}{suffix}(.gz) in {directory}')


def load_and_preprocess(case_dir):
    name = case_dir.name
    vols = []
    ref  = None
    mods = ['_flair.nii', '_t1.nii', '_t1ce.nii', '_t2.nii']
    for mod in mods:
        path = find_file(case_dir, name, mod)
        img  = nib.load(str(path))
        if ref is None:
            ref = img
        vol  = img.get_fdata(dtype=np.float32)
        mask = vol > 0
        if mask.sum() > 0:
            vol[mask] -= vol[mask].mean()
            vol[mask] /= vol[mask].std() + 1e-8
        vols.append(vol)
    tensor = torch.from_numpy(
        np.stack(vols, axis=0)).unsqueeze(0)  # (1, 4, D, H, W)
    return tensor, ref


def downsample_tensor(tensor, factor=0.5):
    vol      = tensor.squeeze(0).numpy()
    vol_down = np.stack([
        ndimage_zoom(vol[c], factor, order=1)
        for c in range(4)
    ], axis=0)
    return torch.from_numpy(vol_down).unsqueeze(0)


def load_model():
    log(f'Loading model to {IG_DEVICE}...')
    model = UNet3D(base=BASE_CH).to(IG_DEVICE)
    ckpt  = torch.load(MODEL_PATH, map_location=IG_DEVICE,
                       weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    log(f'  Parameters : {sum(p.numel() for p in model.parameters()):,}')
    log(f'  Epoch      : {ckpt["epoch"]}  '
        f'val Dice: {ckpt["val_dice"]:.4f}')
    return model


# ════════════════════════════════════════════════════════════════════
# INTEGRATED GRADIENTS — CUDA EDITION
# ════════════════════════════════════════════════════════════════════

def integrated_gradients(model, tensor, head_idx, n_steps=50):
    """
    Integrated Gradients on CUDA.
    Graph deleted + VRAM cleared after every step.

    tensor   : (1, 4, D, H, W) on IG_DEVICE
    head_idx : 0=ED, 1=NCR, 2=ET
    Returns  : (4, D, H, W) numpy attribution map
    """
    baseline = torch.zeros_like(tensor, device=IG_DEVICE)
    alphas   = np.linspace(0, 1, n_steps + 1)
    grads    = []

    for step_idx, alpha in enumerate(alphas):
        interp = (baseline + float(alpha) *
                  (tensor - baseline)).detach().clone()
        interp = interp.to(IG_DEVICE).requires_grad_(True)

        morph  = torch.zeros(1, 4, *tensor.shape[2:],
                             device=IG_DEVICE)

        model.train()
        with torch.enable_grad():
            outputs = model(interp, morph)
            score   = torch.softmax(
                outputs[head_idx], dim=1
            )[:, 1].mean()
            score.backward()
        model.eval()

        if interp.grad is None:
            log(f'  WARNING: None grad at step {step_idx}')
            grads.append(np.zeros(tensor.squeeze(0).cpu().shape))
            del interp, morph, outputs, score
            torch.cuda.empty_cache()
            continue

        # extract immediately — move to CPU — free GPU memory
        grad_np = interp.grad.detach().cpu().squeeze(0).numpy().copy()
        grads.append(grad_np)

        del interp, morph, outputs, score
        torch.cuda.empty_cache()   # release VRAM each step

        if (step_idx + 1) % 10 == 0:
            used = torch.cuda.memory_allocated() / 1024**2
            log(f'    step {step_idx+1}/{n_steps+1}  '
                f'grad_norm={np.abs(grad_np).mean():.8f}  '
                f'VRAM={used:.0f}MB')

    avg_grads = np.stack(grads).mean(axis=0)
    ig        = avg_grads * tensor.squeeze(0).cpu().numpy()
    return ig


# ════════════════════════════════════════════════════════════════════
# CHANNEL IMPORTANCE
# ════════════════════════════════════════════════════════════════════

def channel_importance(ig):
    return np.abs(ig).mean(axis=(1, 2, 3))


# ════════════════════════════════════════════════════════════════════
# PLOTS
# ════════════════════════════════════════════════════════════════════

def plot_case_modality(importances, case_name, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor='white')
    colours   = ['#2196F3', '#9C27B0', '#F44336', '#4CAF50']
    for ax, head_name in zip(axes, HEADS):
        vals = importances[head_name]
        bars = ax.bar(MODALITIES, vals, color=colours,
                      edgecolor='white', linewidth=0.5)
        ax.set_title(f'{head_name} Head', fontsize=13,
                     fontweight='bold')
        ax.set_ylabel('Mean |Attribution|', fontsize=10)
        ax.set_ylim(0, vals.max() * 1.3 + 1e-8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + vals.max() * 0.02,
                    f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    fig.suptitle(
        f'Integrated Gradients — Modality Importance\n{case_name}',
        fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_aggregate_summary(all_importances, n_cases, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='white')
    colours   = ['#2196F3', '#9C27B0', '#F44336', '#4CAF50']
    for ax, head_name in zip(axes, HEADS):
        data  = all_importances[head_name]
        means = data.mean(axis=0)
        stds  = data.std(axis=0)
        bars  = ax.bar(MODALITIES, means, yerr=stds, color=colours,
                       edgecolor='white', linewidth=0.5,
                       capsize=5, error_kw={'linewidth': 1.5})
        ax.set_title(f'{head_name} Head  (n={n_cases})',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('Mean |IG| ± std', fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        top = (means + stds).max()
        ax.set_ylim(0, top * 1.35 + 1e-8)
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + s + top * 0.03,
                    f'{m:.4f}', ha='center', va='bottom', fontsize=8)
    fig.suptitle(
        'Integrated Gradients — MRI Modality Importance per Head\n'
        f'n={n_cases} test cases  |  steps={N_STEPS}  |  '
        f'device={IG_DEVICE}',
        fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    log(f'  Summary chart → {out_path}')


def plot_heatmap(all_importances, n_cases, out_path):
    data    = np.array([
        all_importances[h].mean(axis=0) for h in HEADS
    ])
    row_max = data.max(axis=1, keepdims=True)
    norm    = data / (row_max + 1e-10)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor='white')
    im = ax.imshow(norm, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(4));   ax.set_xticklabels(MODALITIES, fontsize=13)
    ax.set_yticks(range(3));   ax.set_yticklabels(HEADS, fontsize=13)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f'{norm[i,j]:.2f}',
                    ha='center', va='center', fontsize=12,
                    fontweight='bold',
                    color='black' if norm[i,j] < 0.65 else 'white')
    plt.colorbar(im, ax=ax, label='Normalised importance',
                 fraction=0.03, pad=0.04)
    ax.set_title(
        f'Modality Importance per Head (row-normalised)  n={n_cases}',
        fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    log(f'  Heatmap → {out_path}')


# ════════════════════════════════════════════════════════════════════
# SAVE NIFTI
# ════════════════════════════════════════════════════════════════════

def save_ig_nifti(ig_3d, ref_img, out_path):
    orig_shape = ref_img.get_fdata().shape
    if ig_3d.shape != orig_shape:
        factors = tuple(o / i for o, i in zip(orig_shape, ig_3d.shape))
        ig_3d   = ndimage_zoom(ig_3d, factors, order=1)
    out = nib.Nifti1Image(ig_3d.astype(np.float32),
                           affine=ref_img.affine,
                           header=ref_img.header)
    nib.save(out, str(out_path))


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    with open(SPLIT_JSON) as f:
        split = json.load(f)

    test_cases = split['test'][:N_CASES]
    combined   = Path(COMBINED)
    model      = load_model()

    log(f'\n{"="*60}')
    log(f'  Integrated Gradients  A6000 edition')
    log(f'{"="*60}')
    log(f'  Device     : {IG_DEVICE}')
    log(f'  Cases      : {N_CASES}')
    log(f'  Steps      : {N_STEPS}')
    log(f'  Downsample : {DOWNSAMPLE}')
    log(f'  Output     : {OUT_DIR}')
    if IG_DEVICE == 'cuda':
        total_vram = torch.cuda.get_device_properties(0).total_memory
        log(f'  VRAM total : {total_vram/1024**3:.1f} GB')
    log(f'{"="*60}')

    all_importances = {h: [] for h in HEADS}
    csv_rows        = []

    for i, name in enumerate(test_cases):
        case_dir = combined / name
        log(f'\n[{i+1}/{len(test_cases)}] {name}')

        try:
            tensor, ref = load_and_preprocess(case_dir)

            if DOWNSAMPLE:
                tensor_ig = downsample_tensor(tensor, DOWNSAMPLE_F)
                log(f'  Downsampled: {list(tensor.shape)} → '
                    f'{list(tensor_ig.shape)}')
            else:
                tensor_ig = tensor

            # move to GPU
            tensor_ig = tensor_ig.to(IG_DEVICE)

            case_importances = {}

            for head_name in HEADS:
                head_idx = HEAD_IDX[head_name]
                log(f'  [{head_name}] head_idx={head_idx}  '
                    f'steps={N_STEPS}...')

                ig  = integrated_gradients(
                    model, tensor_ig, head_idx, N_STEPS)
                imp = channel_importance(ig)
                case_importances[head_name] = imp
                all_importances[head_name].append(imp)

                ig_sum  = ig.sum(axis=0)
                nii_out = Path(OUT_DIR) / \
                    f'{name}_ig_{head_name.lower()}.nii.gz'
                save_ig_nifti(ig_sum, ref, nii_out)

                for m_idx, mod in enumerate(MODALITIES):
                    csv_rows.append({
                        'case':          name,
                        'head':          head_name,
                        'modality':      mod,
                        'mean_abs_attr': float(imp[m_idx]),
                    })

                log(f'    {dict(zip(MODALITIES, imp.round(6)))}')

            chart = Path(OUT_DIR) / f'{name}_ig_modality.png'
            plot_case_modality(case_importances, name, chart)
            log(f'  Chart → {chart.name}')

            # free tensor from GPU after case
            del tensor_ig
            torch.cuda.empty_cache()

        except Exception as e:
            log(f'  ERROR: {e}')
            import traceback; traceback.print_exc()

    for h in HEADS:
        all_importances[h] = np.array(all_importances[h])

    n_done = len(all_importances[HEADS[0]])

    csv_path = Path(OUT_DIR) / 'ig_aggregate.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['case', 'head', 'modality', 'mean_abs_attr'])
        writer.writeheader()
        writer.writerows(csv_rows)

    plot_aggregate_summary(all_importances, n_done,
        Path(OUT_DIR) / 'ig_summary_chart.png')
    plot_heatmap(all_importances, n_done,
        Path(OUT_DIR) / 'ig_heatmap.png')

    log(f'\n{"="*60}')
    log(f'  SUMMARY — n={n_done} cases  steps={N_STEPS}')
    log(f'{"="*60}')
    log(f'  {"Head":<6} {"FLAIR":>10} {"T1":>10} '
        f'{"T1ce":>10} {"T2":>10}')
    log(f'  {"-"*46}')
    for head_name in HEADS:
        means      = np.abs(all_importances[head_name]).mean(axis=0)
        means_norm = means / means.max()
        log(f'  {head_name} (raw)        : '
            f'{dict(zip(MODALITIES, means.round(8)))}')
        log(f'  {head_name} (normalised) : '
            f'{dict(zip(MODALITIES, means_norm.round(3)))}')

    log(f'\n  CSV    : {csv_path}')
    log(f'  Charts : {OUT_DIR}/')
    log(f'  Done   : {n_done}/{len(test_cases)} cases')


if __name__ == '__main__':
    main()
