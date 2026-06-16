import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
import plotly.graph_objects as go
from skimage import measure
import sys, zipfile, tempfile
from pathlib import Path
from monai.inferers import SlidingWindowInferer

# ─── SETUP PATHS ─────────────────────────────────────────────────────
# Points to YOUR actual project src folder
PROJECT_SRC = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\src"
MODEL_PATH  = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\checkpoints\best_model.pt"

sys.path.insert(0, PROJECT_SRC)

try:
    from model    import UNet3D         
    from evaluate import (
        dice_score, hausdorff95,
        sensitivity, specificity
    )
except ImportError as e:
    st.error(f"Import error: {e}\nCheck that PROJECT_SRC points to your src/ folder.")
    st.stop()

# ─── PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Beyin Tümör Segmentation",
    layout="wide",
    page_icon="🧠"
)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODALITIES = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]

# ─── MODEL LOADING ────────────────────────────────────────────────────
# @st.cache_resource ensures the model loads ONCE and stays in memory.
# This calls YOUR UNet3D from YOUR model.py with YOUR checkpoint weights.
@st.cache_resource
def load_model():
    """
    Loads YOUR trained 3D U-Net from your checkpoint.
    UNet3D uses default args: in_ch=4, num_classes=4, base=32
    """
    model = UNet3D(base=32).to(DEVICE)   # matches your training config
    ckpt  = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    epoch = ckpt.get("epoch", "?")
    loss  = ckpt.get("train_loss", "?")
    st.sidebar.success(f"Model loaded ✓  epoch {epoch}  loss {loss:.4f}"
                       if isinstance(loss, float) else f"Model loaded ✓  epoch {epoch}")
    return model


def find_file(tmpdir: Path, suffix: str) -> Path | None:
    """Find a modality file by suffix, case-insensitive, .nii or .nii.gz."""
    for f in Path(tmpdir).rglob("*"):
        n = f.name.lower()
        if n.endswith(suffix.lower()) or n.endswith(suffix.lower() + ".gz"):
            return f
    return None

from scipy.ndimage import label as cc_label
# ─── 3D MESH VISUALIZATION ───────────────────────────────────────────
def plot_3d_mesh(seg: np.ndarray) -> go.Figure:
    """
    Marching cubes on downsampled prediction.
    Removes small disconnected blobs before meshing to reduce noise.
    Downsampling by 2 keeps rendering fast without losing structure.
    """
    cleaned = seg.copy()
    for label_val in [1, 2, 4]:
        binary          = (seg == label_val)
        labeled, n_comp = cc_label(binary)
        for comp_idx in range(1, int(n_comp) + 1):
            if (labeled == comp_idx).sum() < 200:
                # Remove small disconnected components
                cleaned[labeled == comp_idx] = 0

    low = cleaned[::2, ::2, ::2]
    fig = go.Figure()

    label_cfg = {
        1: ("Necrotic Core",     "red"),
        2: ("Peritumoral Edema", "green"),
        4: ("Enhancing Tumor",   "royalblue"),
    }
    for val, (name, color) in label_cfg.items():
        binary = (low == val)
        if not np.any(binary) or np.all(binary):
            continue
        verts, faces, _, _ = measure.marching_cubes(binary, level=0.5)
        x, y, z = verts.T
        i, j, k = faces.T
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z, i=i, j=j, k=k,
            color=color, opacity=0.5,
            name=name, showlegend=True,

            flatshading=False,  # smoother appearance
            lighting=dict(
                ambient=0.6,
                diffuse=0.8,
                roughness=0.5,
                specular=0.3
            ),
        ))

    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False,
            bgcolor="rgb(14,17,23)",
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        legend=dict(orientation="h", yanchor="bottom",
                    y=0.02, xanchor="right", x=0.98,
                    font=dict(color="white")),
        paper_bgcolor="rgb(14,17,23)",
    )
    return fig


# ─── MAIN APP ────────────────────────────────────────────────────────
st.sidebar.title("🛠️ Controls")
st.sidebar.markdown(f"**Device:** `{DEVICE}`")
st.sidebar.markdown(f"**Model:** `{Path(MODEL_PATH).name}`")
uploaded = st.sidebar.file_uploader(
    "Upload Patient Zip\n\n*Must contain _flair, _t1, _t1ce, _t2, _seg .nii files*",
    type="zip"
)

if st.sidebar.button("Clear results"):
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

# ── header ──
st.title("🧠 3D U-Net Beyin Tümör Segmentation")
st.caption("3D U-Net with Morphological Guidance · BraTS2020 · Local Inference")

if not uploaded:
    st.info("Upload a patient zip file in the sidebar to begin.")
    st.stop()

# ── inference pipeline ────────────────────────────────────────────────
if "processed" not in st.session_state:
    model = load_model()

    with tempfile.TemporaryDirectory() as tmpdir:
        with st.status("Running 3D segmentation pipeline...",
                       expanded=True) as status:

            # 1. extract
            st.write("📦 Extracting files...")
            with zipfile.ZipFile(uploaded) as z:
                z.extractall(tmpdir)

            # 2. load and preprocess modalities
            st.write("🔬 Preprocessing MRI volumes...")
            vols    = []
            ref_img = None
            for mod in MODALITIES:
                f = find_file(tmpdir, mod)
                if f is None:
                    st.error(f"Missing modality: {mod}")
                    st.stop()
                img = nib.load(str(f))
                if ref_img is None:
                    ref_img = img
                vol  = img.get_fdata(dtype=np.float32)
                mask = vol > 0
                if mask.sum() > 0:
                    vol[mask] -= vol[mask].mean()
                    vol[mask] /= (vol[mask].std() + 1e-8)
                vols.append(vol)

            image  = np.stack(vols, axis=0)             # (4, H, W, D)
            tensor = torch.from_numpy(image).unsqueeze(0).to(DEVICE)

            # 3. ground truth (optional — skip gracefully if absent)
            gt_path = find_file(tmpdir, "_seg.nii")
            gt_vol  = None
            if gt_path:
                gt_vol = nib.load(str(gt_path)).get_fdata().astype(np.uint8)
                gt_vol[gt_vol == 4] = 3   # remap to match model output

            # 4. morphological guidance
            # ── CRITICAL: morph must match input spatial dims exactly ──
            # We use a zero morph map because gt is not always available
            # and the model handles it gracefully (validation loop behaviour).
            # If gt is available we compute the real morph map.
            st.write("📐 Building morphological guidance map...")
            if gt_vol is not None:
                from morphology import morphological_maps
                morph = morphological_maps(
                    gt_vol.astype(np.float32)
                ).unsqueeze(0).to(DEVICE)   # (1, 4, H, W, D)
            else:
                morph = torch.zeros(
                    1, 4, *image.shape[1:], device=DEVICE
                )

            # 5. sliding window inference — YOUR model, YOUR weights
            st.write("⚡ Running sliding window inference (128³ · 50% overlap)...")
            inferer = SlidingWindowInferer(
                roi_size      = (128, 128, 128),
                sw_batch_size = 1,
                overlap       = 0.5,
                mode          = "gaussian",
            )
            with torch.no_grad():
                # Model returns (out_ed, out_ncr, out_et) — three binary
                # logit tensors. Combine into a single (B,4,D,H,W) probability
                # map so SlidingWindowInferer can aggregate patches normally.
                # ch0=BG, ch1=NCR, ch2=ED, ch3=ET (remapped to 4 later).
                def _model_fn(x):
                    m = F.interpolate(morph, size=x.shape[2:],
                                      mode="trilinear", align_corners=False)
                    out_ed, out_ncr, out_et = model(x, m)
                    p_ncr = torch.softmax(out_ncr, dim=1)[:, 1:2]
                    p_ed  = torch.softmax(out_ed,  dim=1)[:, 1:2]
                    p_et  = torch.softmax(out_et,  dim=1)[:, 1:2]
                    p_bg  = 1.0 - torch.cat(
                        [p_ncr, p_ed, p_et], dim=1
                    ).max(dim=1, keepdim=True).values
                    return torch.cat([p_bg, p_ncr, p_ed, p_et], dim=1)

                output = inferer(tensor, _model_fn)

            # 6. post-process — argmax, remap, no size inflation
            pred_vol = torch.argmax(output, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            pred_vol[pred_vol == 3] = 4   # remap class 3 → label 4

            # ── size check: pred MUST match original image shape ──
            # SlidingWindowInferer preserves input spatial dims so this
            # should always be true, but we assert to catch edge cases.
            assert pred_vol.shape == vols[0].shape, (
                f"Shape mismatch: pred {pred_vol.shape} vs image {vols[0].shape}. "
                "This should not happen with SlidingWindowInferer."
            )

            # 7. metrics (only if ground truth available)
            results = {}
            if gt_vol is not None:
                st.write("📊 Computing evaluation metrics...")
                gt_eval = gt_vol.copy()
                gt_eval[gt_eval == 3] = 4  # restore label 4 for evaluation
                for name, lbl in {"NCR": 1, "ED": 2, "ET": 4}.items():
                    p_bin = (pred_vol == lbl)
                    g_bin = (gt_eval  == lbl)
                    d  = dice_score(p_bin, g_bin)
                    h  = hausdorff95(p_bin, g_bin)
                    se = sensitivity(p_bin, g_bin)
                    sp = specificity(p_bin, g_bin)
                    results[name] = {
                        "Dice":        round(float(d),  4),
                        "HD95":        round(float(h),  3) if not np.isnan(h) else "n/a",
                        "Sensitivity": round(float(se), 4),
                        "Specificity": round(float(sp), 4),
                    }

            # 8. volumes
            zooms     = ref_img.header.get_zooms()
            voxel_vol = float(zooms[0] * zooms[1] * zooms[2]) / 1000  # cc

            status.update(label="✅ Segmentasyon bitti!", state="complete")

    st.session_state.processed = {
        "image":    image,
        "pred":     pred_vol,
        "gt":       gt_vol,
        "metrics":  results,
        "voxel_cc": voxel_vol,
        "zooms":    zooms,
    }

# ── DASHBOARD ─────────────────────────────────────────────────────────
d = st.session_state.processed

# top metric strip
if d["metrics"]:
    avg_d  = np.mean([v["Dice"] for v in d["metrics"].values()])
    avg_se = np.mean([v["Sensitivity"] for v in d["metrics"].values()])
    avg_sp = np.mean([v["Specificity"] for v in d["metrics"].values()])
    hd_vals = [v["HD95"] for v in d["metrics"].values() if v["HD95"] != "n/a"]
    avg_hd = np.mean(hd_vals) if hd_vals else float("nan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Dice",        f"{avg_d:.3f}")
    c2.metric("Mean Sensitivity", f"{avg_se:.3f}")
    c3.metric("Mean Specificity", f"{avg_sp:.3f}")
    c4.metric("Mean HD95",        f"{avg_hd:.2f} vx" if not np.isnan(avg_hd) else "n/a")

st.divider()

# 3D mesh + side tables
col_mesh, col_tables = st.columns([2, 1])

with col_mesh:
    st.subheader("3B Tümör Rekonstrüksiyonu")
    st.plotly_chart(
        plot_3d_mesh(d["pred"]),
        use_container_width=True
    )
    zooms     = d["zooms"]
    voxel_cc  = d["voxel_cc"]
    edema_cc  = round(int((d["pred"] == 2).sum()) * voxel_cc, 1)
    et_cc     = round(int((d["pred"] == 4).sum()) * voxel_cc, 1)
    ncr_cc    = round(int((d["pred"] == 1).sum()) * voxel_cc, 1)

    if d["gt"] is not None:
        gt_edema_cc = round(int((d["gt"] == 2).sum()) * voxel_cc, 1)
        gt_et_cc    = round(int((d["gt"] == 3).sum()) * voxel_cc, 1)  # GT: 4 remapped to 3
        gt_ncr_cc   = round(int((d["gt"] == 1).sum()) * voxel_cc, 1)
        st.caption(
            f"Edema: {edema_cc} cc (GT: {gt_edema_cc} cc)  ·  "
            f"Enhancing Tumor: {et_cc} cc (GT: {gt_et_cc} cc)  ·  "
            f"Necrotic Core: {ncr_cc} cc (GT: {gt_ncr_cc} cc)  ·  "
            f"(1 cc ≈ 1 mL)"
        )
    else:
        st.caption(
            f"Edema: {edema_cc} cc  ·  "
            f"Enhancing Tumor: {et_cc} cc  ·  "
            f"Necrotic Core: {ncr_cc} cc  ·  "
            f"(1 cc ≈ 1 mL)"
        )

with col_tables:
    # volume table
    st.subheader("📦 Tümör Hacimleri")
    vol_rows = []
    for label, name in [(1, "NCR"), (2, "Edema"), (4, "Enhancing")]:
        n_vox  = int((d["pred"] == label).sum())
        vol_cc = round(n_vox * d["voxel_cc"], 3)
        row = {"Region": name, "Pred Voxels": n_vox, "Pred Vol (cc)": vol_cc}
        if d["gt"] is not None:
            gt_label    = 3 if label == 4 else label  # GT: label 4 remapped to 3
            gt_vox      = int((d["gt"] == gt_label).sum())
            row["GT Voxels"]   = gt_vox
            row["GT Vol (cc)"] = round(gt_vox * d["voxel_cc"], 3)
        vol_rows.append(row)
    for name, pred_labels in [("WT", [1, 2, 4]), ("TC", [1, 4])]:
        n_vox  = int(np.isin(d["pred"], pred_labels).sum())
        vol_cc = round(n_vox * d["voxel_cc"], 3)
        row = {"Region": name, "Pred Voxels": n_vox, "Pred Vol (cc)": vol_cc}
        if d["gt"] is not None:
            gt_labels   = [3 if l == 4 else l for l in pred_labels]  # remap 4→3 for GT
            gt_vox      = int(np.isin(d["gt"], gt_labels).sum())
            row["GT Voxels"]   = gt_vox
            row["GT Vol (cc)"] = round(gt_vox * d["voxel_cc"], 3)
        vol_rows.append(row)
    st.table(pd.DataFrame(vol_rows))

    # metrics table
    if d["metrics"]:
        st.subheader("📊 Değerlendirme Metrikler")
        metric_rows = []
        for region, m in d["metrics"].items():
            metric_rows.append({
                "Region":      region,
                "Dice":        m["Dice"],
                "Sensitivity": m["Sensitivity"],
                "Specificity": m["Specificity"],
                "HD95":        m["HD95"],
            })
        st.table(pd.DataFrame(metric_rows))
    else:
        st.info("No ground truth seg file found in zip — metrics unavailable.")

st.divider()

# axial slice navigator — SAME SCALE for pred and gt
st.subheader("🔍 Axial Slice Navigator")
n_slices = d["pred"].shape[2]
idx      = st.slider("Slice", 0, n_slices - 1, n_slices // 2)

cols = st.columns(1 if d["gt"] is None else 2)

for col, key, title in zip(
    cols,
    ["pred", "gt"] if d["gt"] is not None else ["pred"],
    ["3D U-Net Prediction", "Ground Truth"] if d["gt"] is not None else ["3D U-Net Prediction"],
):
    with col:
        vol_slice = d[key][:, :, idx] if d[key] is not None else None
        fig, ax   = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#0e1117")
        ax.set_facecolor("#0e1117")

        # background — T1ce (channel 2), axial slice
        bg = d["image"][2, :, :, idx]
        ax.imshow(bg, cmap="gray", origin="lower",
                  # force consistent display range so both panels match
                  vmin=bg.min(), vmax=bg.max())

        if vol_slice is not None:
            # overlay only where label > 0
            masked = np.ma.masked_where(vol_slice == 0, vol_slice)
            ax.imshow(masked, cmap="jet", alpha=0.5, origin="lower",
                      vmin=1, vmax=4)

        ax.set_title(title, color="white", fontsize=12)
        ax.axis("off")
        plt.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

st.divider()

# ─── GRADCAM ──────────────────────────────────────────────────────────
st.subheader("🔥 GradCAM Explainability")

@st.cache_resource
def _load_model_cpu():
    m = UNet3D(base=32)
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def _build_gradcam_figure(image: np.ndarray, pred: np.ndarray):
    from gradcam import GradCAM3D
    CROP = 128

    coords = np.argwhere(pred > 0)
    if len(coords) == 0:
        centre = [s // 2 for s in pred.shape]
    else:
        centre = [int(x) for x in coords.mean(axis=0)]

    S = image.shape[1:]
    o = [max(0, min(centre[i] - CROP // 2, S[i] - CROP)) for i in range(3)]
    crop = image[:, o[0]:o[0]+CROP, o[1]:o[1]+CROP, o[2]:o[2]+CROP]

    model_cpu  = _load_model_cpu()
    gcam       = GradCAM3D(model_cpu, model_cpu.dec1)
    tensor_cpu = torch.from_numpy(crop).unsqueeze(0).float()

    class_names = ["NCR/NET", "Ödem (ED)", "Kontrast Tutan (ET)"]
    head_order  = [1, 0, 2]
    cams = {cls: gcam.generate(tensor_cpu, hidx)
            for cls, hidx in zip(class_names, head_order)}

    def norm(a):
        mn, mx = a.min(), a.max()
        return (a - mn) / (mx - mn + 1e-8)

    fig, axes = plt.subplots(3, 4, figsize=(20, 13))
    fig.patch.set_facecolor("#0d0d0d")
    fig.suptitle("GradCAM – Tümör Sınıfı Aktivasyonları",
                 color="white", fontsize=13, fontweight="bold")

    for row, cls_name in enumerate(class_names):
        cam     = cams[cls_name]
        ax_idx  = int(np.argmax(cam.mean(axis=(1, 2))))
        cor_idx = int(np.argmax(cam.mean(axis=(0, 2))))

        bg_ax    = np.rot90(crop[2, ax_idx, :, :])
        bg_cor   = np.rot90(crop[2, :, cor_idx, :])
        heat_ax  = np.rot90(cam[ax_idx, :, :])
        heat_cor = np.rot90(cam[:, cor_idx, :])

        for c in range(4):
            axes[row, c].set_facecolor("#0d0d0d")
            axes[row, c].axis("off")

        axes[row, 0].imshow(norm(bg_ax), cmap="gray", origin="upper")
        axes[row, 0].set_title("T1ce (raw)", color="#94a3b8", fontsize=9)
        axes[row, 0].set_ylabel(cls_name, color="white", fontsize=11, fontweight="bold")

        axes[row, 1].imshow(norm(bg_ax), cmap="gray", origin="upper")
        if heat_ax.max() > 0:
            axes[row, 1].imshow(heat_ax, cmap="jet", alpha=0.75,
                                vmin=0, vmax=1.0, origin="upper")
        axes[row, 1].set_title("Axial", color="white", fontsize=10)

        axes[row, 2].imshow(norm(bg_cor), cmap="gray", origin="upper")
        if heat_cor.max() > 0:
            axes[row, 2].imshow(heat_cor, cmap="jet", alpha=0.75,
                                vmin=0, vmax=1.0, origin="upper")
        axes[row, 2].set_title("Coronal", color="white", fontsize=10)

        full_sl = image[2, o[0] + ax_idx, :, :]
        axes[row, 3].imshow(np.rot90(norm(full_sl)), cmap="gray", origin="upper")
        axes[row, 3].set_title("Full slice\n(context)", color="#fbbf24", fontsize=9)

    cbar_ax = fig.add_axes((0.93, 0.11, 0.012, 0.75))
    sm = plt.cm.ScalarMappable(cmap="jet", norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("GradCAM activation", color="white",
                   fontsize=10, rotation=270, labelpad=15)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    fig.subplots_adjust(left=0.05, right=0.90, top=0.94, bottom=0.02,
                        hspace=0.10, wspace=0.05)
    return fig


if "gradcam_fig" not in st.session_state:
    st.caption("Generates a 3×4 grid: one row per tumour class (NCR, ED, ET), "
               "columns show T1ce raw · axial overlay · coronal overlay · full-slice context.")
    if st.button("▶ Run GradCAM Analysis", help="Runs on CPU — expect ~30 s"):
        with st.spinner("Computing GradCAM activations on CPU..."):
            gc_fig = _build_gradcam_figure(d["image"], d["pred"])
            st.session_state.gradcam_fig = gc_fig
        st.rerun()

if "gradcam_fig" in st.session_state:
    st.pyplot(st.session_state.gradcam_fig, use_container_width=True)