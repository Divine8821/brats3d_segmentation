"""
shap_explainability.py — A6000 48GB edition (fully fixed)
GradientSHAP for multi-head 3D U-Net.

Fixes vs previous version:
  - grads_all never empty — zero array appended before every continue
  - non-finite gradient check — NaN/Inf replaced with zeros
  - guard at np.stack — returns zeros if collection is empty
  - per-step VRAM log on CUDA
  - robust to missing/empty tumour regions in any case

Usage:
    python /workspace/src/shap.py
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
OUT_DIR      = '/workspace/analysis/shap'

N_TEST_CASES = 30
N_BG_CASES   = 10
N_STEPS      = 20
DOWNSAMPLE   = False   # 48 GB VRAM — full resolution
DOWNSAMPLE_F = 0.5

DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'

BASE_CH      = 32
MODALITIES   = ['FLAIR', 'T1', 'T1ce', 'T2']
HEADS        = ['NCR', 'ED', 'ET']
HEAD_IDX     = {'NCR': 1, 'ED': 0, 'ET': 2}
# ─────────────────────────────────────────────────────────────────────

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg): print(msg, flush=True)


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory, name, suffix):
    for ext in ('', '.gz'):
        f = directory / f'{name}{suffix}{ext}'
        if f.exists():
            return f
    raise FileNotFoundError(f'Cannot find {name}{suffix}')


def load_and_preprocess(case_dir):
    name = case_dir.name
    vols = []
    mods = ['_flair.nii', '_t1.nii', '_t1ce.nii', '_t2.nii']
    for mod in mods:
        path = find_file(case_dir, name, mod)
        vol  = nib.load(str(path)).get_fdata(dtype=np.float32)
        mask = vol > 0
        if mask.sum() > 0:
            vol[mask] -= vol[mask].mean()
            vol[mask] /= vol[mask].std() + 1e-8
        vols.append(vol)
    return torch.from_numpy(
        np.stack(vols, axis=0)).unsqueeze(0)   # (1,4,D,H,W) CPU


def downsample_tensor(tensor, factor=0.5):
    vol = tensor.squeeze(0).numpy()
    vol_down = np.stack([
        ndimage_zoom(vol[c], factor, order=1) for c in range(4)
    ], axis=0)
    return torch.from_numpy(vol_down).unsqueeze(0)


def load_model():
    log(f'Loading model to {DEVICE}...')
    model = UNet3D(base=BASE_CH).to(DEVICE)
    ckpt  = torch.load(MODEL_PATH, map_location=DEVICE,
                       weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    log(f'  Epoch {ckpt["epoch"]}  val Dice {ckpt["val_dice"]:.4f}')
    return model


# ════════════════════════════════════════════════════════════════════
# HEAD WRAPPER
# ════════════════════════════════════════════════════════════════════

class HeadWrapper(torch.nn.Module):
    """Returns scalar foreground probability for one binary head."""
    def __init__(self, model, head_idx):
        super().__init__()
        self.model    = model
        self.head_idx = head_idx

    def forward(self, x):
        morph   = torch.zeros(x.shape[0], 4, *x.shape[2:],
                              device=x.device)
        # train mode required for gradient flow through BatchNorm
        self.model.train()
        outputs = self.model(x, morph)
        self.model.eval()
        head  = outputs[self.head_idx]
        score = torch.softmax(head, dim=1)[:, 1].mean(dim=(1,2,3))
        return score.unsqueeze(1)   # (B, 1)


# ════════════════════════════════════════════════════════════════════
# GRADIENT SHAP — FULLY ROBUST
# ════════════════════════════════════════════════════════════════════

def compute_channel_shap(model, tensor, head_idx,
                          background_tensors, n_steps=20):
    """
    GradientSHAP per input channel.
    Robust to None gradients, non-finite values, empty collections.

    tensor             : (1,4,D,H,W) on DEVICE
    background_tensors : list of (1,4,D,H,W) CPU tensors
    head_idx           : 0=ED, 1=NCR, 2=ET
    n_steps            : integration steps per background

    Returns: (4,) float32 array — attribution per modality
             zeros if no valid gradients were collected
    """
    wrapper = HeadWrapper(model, head_idx).to(DEVICE)
    wrapper.eval()

    grads_all = []
    n_total   = len(background_tensors) * (n_steps + 1)
    n_valid   = 0

    for bg_idx, bg_cpu in enumerate(background_tensors):
        bg = bg_cpu.to(DEVICE)

        for step_idx, alpha in enumerate(
                np.linspace(0, 1, n_steps + 1)):

            interp = (bg + float(alpha) * (tensor - bg)
                      ).detach().clone()
            interp.requires_grad_(True)

            try:
                with torch.enable_grad():
                    score = wrapper(interp).mean()
                    score.backward()
            except Exception as e:
                log(f'    WARNING: backward failed bg={bg_idx} '
                    f'step={step_idx}: {e}')
                # FIX: append zeros BEFORE continue so list never empty
                grads_all.append(np.zeros(4, dtype=np.float32))
                del interp, score
                if DEVICE == 'cuda':
                    torch.cuda.empty_cache()
                continue

            # FIX: check None before accessing .squeeze
            if interp.grad is None:
                log(f'    WARNING: None grad bg={bg_idx} step={step_idx}')
                grads_all.append(np.zeros(4, dtype=np.float32))
                del interp, score
                if DEVICE == 'cuda':
                    torch.cuda.empty_cache()
                continue

            g = (interp.grad
                       .squeeze(0)
                       .mean(dim=(1,2,3))
                       .detach()
                       .cpu()
                       .numpy()
                       .copy())

            # FIX: check for non-finite values (NaN / Inf)
            if not np.isfinite(g).all():
                log(f'    WARNING: non-finite grad bg={bg_idx} '
                    f'step={step_idx} — replaced with zeros')
                grads_all.append(np.zeros(4, dtype=np.float32))
            else:
                grads_all.append(g)
                n_valid += 1

            del interp, score
            if DEVICE == 'cuda':
                torch.cuda.empty_cache()

        del bg
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()

    log(f'    valid gradients: {n_valid}/{n_total}')

    # FIX: guard at stack — return zeros if collection somehow still empty
    if len(grads_all) == 0:
        log('    WARNING: grads_all empty — returning zeros')
        return np.zeros(4, dtype=np.float32)

    avg_grad = np.stack(grads_all).mean(axis=0)   # (4,)

    # multiply by mean (input - background)
    mean_bg      = torch.stack(background_tensors).mean(0).squeeze(0)
    diff         = (tensor.squeeze(0).cpu().numpy() -
                    mean_bg.numpy())               # (4,D,H,W)
    diff_spatial = diff.mean(axis=(1,2,3))         # (4,)

    result = avg_grad * diff_spatial

    # FIX: final sanity check on output
    if not np.isfinite(result).all():
        log('    WARNING: non-finite result — returning zeros')
        return np.zeros(4, dtype=np.float32)

    return result.astype(np.float32)


# ════════════════════════════════════════════════════════════════════
# PLOTS
# ════════════════════════════════════════════════════════════════════

def plot_shap_summary(all_shap, n_cases, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='white')
    colours   = ['#2196F3', '#9C27B0', '#F44336', '#4CAF50']
    for ax, head_name in zip(axes, HEADS):
        data  = all_shap[head_name]
        means = np.abs(data).mean(axis=0)
        stds  = np.abs(data).std(axis=0)
        bars  = ax.bar(MODALITIES, means, yerr=stds, color=colours,
                       edgecolor='white', linewidth=0.5,
                       capsize=5, error_kw={'linewidth': 1.5})
        ax.set_title(f'{head_name} Head  (n={n_cases})',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('Mean |SHAP| ± std', fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        top = (means + stds).max() + 1e-10
        ax.set_ylim(0, top * 1.35)
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + s + top * 0.03,
                    f'{m:.4f}', ha='center', va='bottom', fontsize=8)
    fig.suptitle(
        f'GradientSHAP — Modality Importance  n={n_cases}  '
        f'{N_BG_CASES} bg × {N_STEPS} steps',
        fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    log(f'  Bar chart → {out_path}')


def plot_shap_heatmap(all_shap, n_cases, out_path):
    data    = np.array([
        np.abs(all_shap[h]).mean(axis=0) for h in HEADS
    ])                                    # (3, 4)
    row_max = data.max(axis=1, keepdims=True)
    norm    = data / (row_max + 1e-10)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor='white')
    im = ax.imshow(norm, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(4));  ax.set_xticklabels(MODALITIES, fontsize=13)
    ax.set_yticks(range(3));  ax.set_yticklabels(HEADS, fontsize=13)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f'{norm[i,j]:.2f}', ha='center', va='center',
                    fontsize=12, fontweight='bold',
                    color='black' if norm[i,j] < 0.65 else 'white')
    plt.colorbar(im, ax=ax, label='Normalised importance',
                 fraction=0.03, pad=0.04)
    ax.set_title(f'Modality Importance per Head  n={n_cases}',
                 fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    log(f'  Heatmap → {out_path}')


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    with open(SPLIT_JSON) as f:
        split = json.load(f)

    test_cases  = split['test'][:N_TEST_CASES]
    train_cases = split['train'][:N_BG_CASES]
    combined    = Path(COMBINED)
    model       = load_model()

    log(f'\n{"="*60}')
    log(f'  GradientSHAP  A6000 edition')
    log(f'{"="*60}')
    log(f'  Device      : {DEVICE}')
    log(f'  Test cases  : {N_TEST_CASES}')
    log(f'  Backgrounds : {N_BG_CASES}')
    log(f'  Steps/bg    : {N_STEPS}')
    log(f'  Downsample  : {DOWNSAMPLE}')
    if DEVICE == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory
        log(f'  VRAM total  : {total/1024**3:.1f} GB')
    log(f'{"="*60}')

    # load backgrounds on CPU — sent to GPU one at a time
    log(f'\nLoading {N_BG_CASES} background cases...')
    background_tensors = []
    for name in train_cases:
        try:
            t = load_and_preprocess(combined / name)
            if DOWNSAMPLE:
                t = downsample_tensor(t, DOWNSAMPLE_F)
            background_tensors.append(t)   # stays CPU
        except Exception as e:
            log(f'  Skip background {name}: {e}')

    if len(background_tensors) == 0:
        raise RuntimeError('No background cases loaded — cannot run SHAP')
    log(f'  Ready: {len(background_tensors)} backgrounds  '
        f'shape {list(background_tensors[0].shape)}')

    all_shap = {h: [] for h in HEADS}
    csv_rows = []

    for i, name in enumerate(test_cases):
        log(f'\n[{i+1}/{len(test_cases)}] {name}')
        try:
            tensor = load_and_preprocess(combined / name)
            if DOWNSAMPLE:
                tensor = downsample_tensor(tensor, DOWNSAMPLE_F)
            tensor = tensor.to(DEVICE)

            for head_name in HEADS:
                head_idx = HEAD_IDX[head_name]
                log(f'  [{head_name}] head_idx={head_idx}  '
                    f'{len(background_tensors)} bg × {N_STEPS} steps...')

                shap_vals = compute_channel_shap(
                    model, tensor, head_idx,
                    background_tensors, N_STEPS)   # (4,) always

                all_shap[head_name].append(shap_vals)
                log(f'    result: '
                    f'{dict(zip(MODALITIES, shap_vals.round(6)))}')

                for m_idx, mod in enumerate(MODALITIES):
                    csv_rows.append({
                        'case':     name,
                        'head':     head_name,
                        'modality': mod,
                        'shap':     float(shap_vals[m_idx]),
                        'abs_shap': float(abs(shap_vals[m_idx])),
                    })

            del tensor
            if DEVICE == 'cuda':
                torch.cuda.empty_cache()

        except Exception as e:
            log(f'  ERROR on case {name}: {e}')
            import traceback; traceback.print_exc()
            # still append zeros so array shapes stay consistent
            for head_name in HEADS:
                if len(all_shap[head_name]) < i + 1:
                    all_shap[head_name].append(
                        np.zeros(4, dtype=np.float32))
                    for m_idx, mod in enumerate(MODALITIES):
                        csv_rows.append({
                            'case':     name,
                            'head':     head_name,
                            'modality': mod,
                            'shap':     0.0,
                            'abs_shap': 0.0,
                        })

    # convert to arrays
    for h in HEADS:
        all_shap[h] = np.array(all_shap[h])

    n_done = len(all_shap[HEADS[0]])

    # save CSVs
    per_case_csv = Path(OUT_DIR) / 'shap_per_case.csv'
    with open(per_case_csv, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['case','head','modality','shap','abs_shap'])
        writer.writeheader()
        writer.writerows(csv_rows)

    import pandas as pd
    df  = pd.read_csv(per_case_csv)
    agg = df.groupby(['head','modality'])['abs_shap'].agg(
        ['mean','std','median']).reset_index()
    agg.to_csv(Path(OUT_DIR) / 'shap_aggregate.csv', index=False)

    # summary table
    log(f'\n{"="*60}')
    log(f'  SHAP Summary  n={n_done}')
    log(f'{"="*60}')
    log(f'  {"Head":<6} {"FLAIR":>10} {"T1":>10} '
        f'{"T1ce":>10} {"T2":>10}')
    log(f'  {"-"*46}')
    for head_name in HEADS:
        means      = np.abs(all_shap[head_name]).mean(axis=0)
        means_norm = means / (means.max() + 1e-10)
        log(f'  {head_name} (raw)       : '
            f'{dict(zip(MODALITIES, means.round(8)))}')
        log(f'  {head_name} (normalised): '
            f'{dict(zip(MODALITIES, means_norm.round(3)))}')

    plot_shap_summary(all_shap, n_done,
        Path(OUT_DIR) / 'shap_modality_summary.png')
    plot_shap_heatmap(all_shap, n_done,
        Path(OUT_DIR) / 'shap_modality_heatmap.png')

    log(f'\n  Per-case CSV  : {per_case_csv}')
    log(f'  Aggregate CSV : {Path(OUT_DIR) / "shap_aggregate.csv"}')
    log(f'  Done.')


if __name__ == '__main__':
    main()
