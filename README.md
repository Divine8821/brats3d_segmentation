# BraTS3D Segmentation — 3D U-Net with Morphological Attention

A 3D U-Net trained on BraTS2020 + BraTS2021 for multi-class brain tumour segmentation with morphological attention gates, squeeze-and-excitation encoder blocks, iterative refinement and multihead and auxiliary losses.

---

## ⚠️ Data Leakage Notice

**The combined dataset exhibits significant data leakage** between train/val/test splits. The analysis detected:

| Split | Nominal Cases | Unique Cases | Contaminated Cases | Clean Cases |
|---|---|---|---|---|
| **Train** | 1,133 | 953 | N/A | 953 |
| **Validation** | 242 | 235 | 95 | 147 |
| **Test** | 245 | 238 | 84 | 161 |

**95 validation cases** and **84 test cases** have near-duplicates or overlaps with the training set. Results reported below are on **clean (uncontaminated) test cases only** (n=161).

---

## Results

### Clean Test Set Performance (n=161 uncontaminated cases)

Evaluated on **161 clean test cases** after removing cases with data leakage.

| Region | Mean Dice | Std Dice | Mean HD95 (mm) | Std HD95 (mm) |
|---|---|---|---|---|
| **Whole Tumour (WT)** | **0.923** | 0.094 | 5.43 | 10.43 |
| **Tumour Core (TC)** | **0.901** | 0.198 | 4.54 | 13.32 |
| **Enhancing Tumour (ET)** | **0.882** | 0.170 | 7.41 | 41.54 |
| NCR (Necrotic Core) | 0.792 | 0.294 | 24.37 | 85.35 |
| Edema | 0.851 | 0.167 | 5.68 | 10.56 |

**Best checkpoint:** epoch 66, Val Dice = 0.7950, Train Loss = 1.0707

**Best Model:** https://drive.google.com/file/d/1jhnkZwZl7cu-MNN5DDgKZI41d9vc27X1/view?usp=sharing

---

## Architecture

```
Input (B, 4, 128, 128, 128) — [FLAIR, T1, T1ce, T2]
    │
    ├── Encoder: 3 × (DoubleConv3D + SEBlock3D + MaxPool)
    │   └── channels: 32 → 64 → 128
    ├── Bottleneck: DoubleConv3D (256 ch)
    │
    ├── Morphological Attention Gates on all skip connections
    │   └── morph input: 4-ch map [dist-transform, erosion, dilation, boundary]
    │
    ├── Decoder: 3 × (ConvTranspose3D + DoubleConv3D)
    │   └── Deep supervision auxiliary heads at dec2 (training only)
    │
    └── 3 binary output heads: ED / NCR / ET  → (B, 2, D, H, W) logits
```

**Total parameters:** 5,635,997 (~5.6M)

### Key design choices

| Component | Detail |
|---|---|
| Loss | Dice + Focal + Boundary (distance-weighted) per head |
| Deep supervision | Auxiliary heads at decoder level 2, weight 0.4 |
| Optimiser | AdamW, LR=1e-4, weight_decay=1e-5 |
| Scheduler | CosineAnnealingLR (T_max=200) |
| Patch size | 128³, batch size 1, sliding window overlap 25% |
| AMP | Mixed precision (CUDA) |
| Early stopping | Patience 30 epochs, warmup 20 epochs, min delta 0.001 |

---

## Training Progression

Training ran for **96 epochs** (resumed from epoch 50), using an NVIDIA RTX A4500 (20 GB VRAM).  
Train loss steadily declined from ~1.13 to ~1.00; validation Dice stabilised at 0.75–0.80.

![Training progression](runs/training_progression.png)

---

## Explainability Results

### BraTS2021_00247_ED_guidedbp.png

![BraTS2021_00247_ED_guidedbp.png](analysis/explainability/guidedbp/BraTS2021_00247_ED_guidedbp.png)

### BraTS2021_00247_ET_guidedbp.png

![BraTS2021_00247_ET_guidedbp.png](analysis/explainability/guidedbp/BraTS2021_00247_ET_guidedbp.png)

### BraTS2021_00247_NCR_guidedbp.png

![BraTS2021_00247_NCR_guidedbp.png](analysis/explainability/guidedbp/BraTS2021_00247_NCR_guidedbp.png)

### ig_heatmap.png

![ig_heatmap.png](analysis/explainability/ig/ig_heatmap.png)

### ig_summary_chart.png

![ig_summary_chart.png](analysis/explainability/ig/ig_summary_chart.png)

### BraTS2021_00247_ED_inputxgradient.png

![BraTS2021_00247_ED_inputxgradient.png](analysis/explainability/inputxgradient/BraTS2021_00247_ED_inputxgradient.png)

### BraTS2021_00247_ET_inputxgradient.png

![BraTS2021_00247_ET_inputxgradient.png](analysis/explainability/inputxgradient/BraTS2021_00247_ET_inputxgradient.png)

### BraTS2021_00247_NCR_inputxgradient.png

![BraTS2021_00247_NCR_inputxgradient.png](analysis/explainability/inputxgradient/BraTS2021_00247_NCR_inputxgradient.png)

### shap_modality_heatmap.png

![shap_modality_heatmap.png](analysis/explainability/shap/shap_modality_heatmap.png)

### shap_modality_summary.png

![shap_modality_summary.png](analysis/explainability/shap/shap_modality_summary.png)

### BraTS2021_00247_ED_smoothgrad.png

![BraTS2021_00247_ED_smoothgrad.png](analysis/explainability/smoothgrad/BraTS2021_00247_ED_smoothgrad.png)

### BraTS2021_00247_ET_smoothgrad.png

![BraTS2021_00247_ET_smoothgrad.png](analysis/explainability/smoothgrad/BraTS2021_00247_ET_smoothgrad.png)

### BraTS2021_00247_NCR_smoothgrad.png

![BraTS2021_00247_NCR_smoothgrad.png](analysis/explainability/smoothgrad/BraTS2021_00247_NCR_smoothgrad.png)

---

## Project Structure

```
brats3d_segmentation/
├── src/
│   ├── model.py            # 3D U-Net with SE + morphological attention
│   ├── losses.py           # MultiHeadLoss (Dice + Focal + Boundary)
│   ├── morphology.py       # Morphological map computation + attention gate
│   ├── train.py            # Training loop with deep supervision
│   ├── evaluate.py         # Dice, HD95, sensitivity, specificity
│   ├── inference.py        # Sliding window inference
│   ├── gradcam.py          # Grad-CAM visualisation
│   ├── dataset.py          # BraTS combined dataset loader
│   ├── combine_dataset.py  # Merges BraTS2020 + BraTS2021
│   ├── precompute_morph.py # Pre-computes distance transform maps
│   └── run_analysis.py     # Batch evaluation → aggregate_metrics.csv
├── analysis/
│   ├── aggregate_metrics.csv  # Per-region evaluation summary (245 cases)
│   ├── per_case_metrics.csv   # Per-case validation/test metrics
│   └── explainability/
│       ├── guidedbp/          # Guided Backprop saliency maps
│       ├── ig/                # Integrated Gradients heatmaps + summary chart
│       ├── inputxgradient/    # Input x Gradient saliency maps
│       ├── shap/              # SHAP modality attribution plots
│       └── smoothgrad/        # SmoothGrad saliency maps
├── checkpoints/            # Model weights (not in git — use Git LFS or Releases)
├── runs/
│   └── training_progression.png
├── app.py                  # Streamlit inference dashboard
├── plot_training.py        # Generates training_progression.png from log
├── requirements.txt
└── .gitignore
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/brats3d_segmentation.git
cd brats3d_segmentation

# 2. Create environment (Python 3.12 recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
# Install PyTorch first (CUDA 12.1):
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

> **Data:** Download BraTS2020 and BraTS2021 from the official [Synapse platform](https://www.synapse.org/).  
> Run `src/combine_dataset.py` to merge them, then `src/precompute_morph.py` to build distance maps.

---

## Training

```bash
# Edit COMBINED_DIR and SPLIT_JSON paths in src/train.py, then:
python src/train.py
```

To resume from a checkpoint set `RESUME_CKPT` to the checkpoint path in `src/train.py`.

---

## Inference (Streamlit App)

```bash
# Update PROJECT_SRC and MODEL_PATH at the top of app.py, then:
streamlit run app.py
```

Upload a patient `.zip` containing the four modality `.nii` files (`_flair`, `_t1`, `_t1ce`, `_t2`) and optionally the ground truth `_seg.nii`.  
The app runs sliding-window inference and displays a 3D mesh reconstruction, per-region metrics, and an axial slice navigator.

---

## Checkpoints

Model weights are **not stored in git** due to size (65 MB each).  
Download from the [Releases](../../releases) page or set up [Git LFS](https://git-lfs.github.com/):

```bash
git lfs install
git lfs track "checkpoints/*.pt"
git add .gitattributes
```

---

## Dataset

- **BraTS2020** — 369 training cases
- **BraTS2021** — 1,251 training cases
- Combined split: 1,133 train / 242 validation / 245 test cases
- Modalities: FLAIR, T1, T1ce, T2 (skull-stripped, co-registered)
- Labels: 0=Background, 1=NCR, 2=Edema, 3/4=Enhancing Tumour

---

## Requirements

- Python 3.12
- CUDA 12.1 (for GPU inference)
- ~20 GB VRAM for 128³ patches (inference works on ~8 GB with smaller overlap)
- See `requirements.txt` for full package list
