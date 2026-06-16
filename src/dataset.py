"""
dataset.py
Combined BraTS2020 + BraTS2021 dataset with JSON-based train/val/test split.
Loads precomputed morph maps (.morph.pt) and boundary DTs (.boundary.pt).
Supports both BraTS2020 (.nii) and BraTS2021 (.nii.gz) naming.
"""
import json
import random
import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset
from monai.transforms import (
    Compose, NormalizeIntensityd, CropForegroundd,
    RandCropByPosNegLabeld, RandFlipd, RandRotate90d,
    ToTensord, ResizeWithPadOrCropd,
)
from morphology import morphological_maps

# ─── CONFIG ──────────────────────────────────────────────────────────
MODALITIES = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]
DEBUG      = False
MAX_CASES  = 4
# ─────────────────────────────────────────────────────────────────────


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def load_nii(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def find_file(directory: Path, name: str, suffix: str) -> Path:
    """Try suffix, then suffix.gz — works for both datasets."""
    for ext in ("", ".gz"):
        f = directory / f"{name}{suffix}{ext}"
        if f.exists():
            return f
    raise FileNotFoundError(
        f"Could not find {name}{suffix}(.gz) in {directory}"
    )


# ════════════════════════════════════════════════════════════════════
# CACHE LOADERS
# ════════════════════════════════════════════════════════════════════

def load_morph(case_dir: Path, name: str,
               seg: np.ndarray) -> torch.Tensor:
    """Load precomputed morph map or compute on-the-fly."""
    cache_path = case_dir / f"{name}.morph.pt"
    if cache_path.exists():
        return torch.load(cache_path, weights_only=True)
    print(f"  [dataset] WARNING: no morph cache for {name} "
          f"— run precompute_morph.py")
    return morphological_maps(seg.astype(np.float32))


def load_boundary_maps(case_dir: Path,
                       name:     str) -> dict | None:
    """
    Load precomputed boundary distance transforms.
    Returns {1: dt_ncr, 2: dt_ed, 3: dt_et} or None.
    """
    bound_path = case_dir / f"{name}.boundary.pt"
    if bound_path.exists():
        return torch.load(bound_path, weights_only=True)
    return None


# ════════════════════════════════════════════════════════════════════
# RESIZE HELPERS
# ════════════════════════════════════════════════════════════════════

def resize_morph(morph: torch.Tensor,
                 target_shape: tuple) -> torch.Tensor:
    return F.interpolate(
        morph.unsqueeze(0).float(),
        size=target_shape,
        mode="trilinear", align_corners=False,
    ).squeeze(0)


def resize_boundary(bt: torch.Tensor,
                    target_shape: tuple) -> torch.Tensor:
    return F.interpolate(
        bt.unsqueeze(0).unsqueeze(0).float(),
        size=target_shape,
        mode="trilinear", align_corners=False,
    ).squeeze(0)   # (1, D, H, W)


# ════════════════════════════════════════════════════════════════════
# TRANSFORMS
# ════════════════════════════════════════════════════════════════════

def get_train_transforms(num_samples: int = 2,
                         patch_size: tuple = (128, 128, 128)) -> Compose:
    return Compose([
        NormalizeIntensityd(
            keys="image", nonzero=True, channel_wise=True),
        CropForegroundd(
            keys=["image", "label"], source_key="image"),
        RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label",
            spatial_size=patch_size, pos=1, neg=1,
            num_samples=num_samples, allow_smaller=True),
        ResizeWithPadOrCropd(
            keys=["image", "label"],
            spatial_size=patch_size, mode="constant"),
        RandFlipd(keys=["image","label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image","label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image","label"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image","label"], prob=0.5, max_k=3),
        ToTensord(keys=["image", "label"]),
    ])


def get_val_transforms() -> Compose:
    return Compose([
        NormalizeIntensityd(
            keys="image", nonzero=True, channel_wise=True),
        ToTensord(keys=["image", "label"]),
    ])


# ════════════════════════════════════════════════════════════════════
# TRAINING DATASET
# ════════════════════════════════════════════════════════════════════

class BraTSCombinedTrain(Dataset):
    """
    Combined BraTS2020 + BraTS2021 training dataset.
    Loads from split.json — train split only.
    Returns patches with keys: image, label, morph,
    dt_ed, dt_ncr, dt_et (boundary DTs for BoundaryLoss).
    """

    def __init__(self, combined_dir: str, split_json: str,
                 num_samples: int = 2,
                 patch_size: tuple = (128, 128, 128)):
        self.root        = Path(combined_dir)
        self.num_samples = num_samples
        self.patch_size  = patch_size
        self.transforms  = get_train_transforms(num_samples, patch_size)

        with open(split_json) as f:
            data = json.load(f)

        # keep only cases that have a precomputed morph map
        root = Path(combined_dir)
        all_cases = data["train"]
        self.cases = [
            c for c in all_cases
            if (root / c / f"{c}.morph.pt").exists()
        ]
        skipped = len(all_cases) - len(self.cases)
        if skipped:
            print(f"[train] skipped {skipped} cases (no morph cache)")

        if DEBUG:
            self.cases = self.cases[:MAX_CASES]
            print(f"[dataset] DEBUG — {len(self.cases)} cases")

        print(f"[train] {len(self.cases)} cases from {combined_dir}")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int):
        case_name = self.cases[idx]
        case_dir  = self.root / case_name

        # load modalities
        vols = []
        for mod in MODALITIES:
            vols.append(load_nii(find_file(case_dir, case_name, mod)))
        image = np.stack(vols, axis=0)           # (4, D, H, W)

        # load segmentation
        seg      = load_nii(
            find_file(case_dir, case_name, "_seg.nii")
        ).astype(np.uint8)
        seg[seg == 4] = 3                         # remap ET 4→3

        # load cached maps
        morph         = load_morph(case_dir, case_name, seg)
        boundary_maps = load_boundary_maps(case_dir, case_name)

        # spatial transforms
        data   = {"image": image, "label": seg[None]}
        result = self.transforms(data)
        patches = result if isinstance(result, list) else [result]

        # attach morph + boundary DTs to each patch
        for patch in patches:
            img_shape      = patch["image"].shape[1:]
            patch["morph"] = resize_morph(morph, img_shape)
            patch["case"]  = case_name

            if boundary_maps is not None:
                patch["dt_ed"]  = resize_boundary(
                    boundary_maps[2], img_shape)   # ED  = label 2
                patch["dt_ncr"] = resize_boundary(
                    boundary_maps[1], img_shape)   # NCR = label 1
                patch["dt_et"]  = resize_boundary(
                    boundary_maps[3], img_shape)   # ET  = label 3
            else:
                # zero DTs → boundary loss term is zero for this sample
                patch["dt_ed"]  = torch.zeros(1, *img_shape)
                patch["dt_ncr"] = torch.zeros(1, *img_shape)
                patch["dt_et"]  = torch.zeros(1, *img_shape)

        # DataLoader expects a single dict, not a list — pick one patch
        return random.choice(patches)


# ════════════════════════════════════════════════════════════════════
# VALIDATION DATASET  (with ground truth)
# ════════════════════════════════════════════════════════════════════

class BraTSCombinedVal(Dataset):
    """
    Validation dataset — has ground truth for real Dice monitoring.
    Returns full volumes for sliding window inference.
    No boundary DTs needed (val loss not computed).
    """

    def __init__(self, combined_dir: str, split_json: str):
        self.root       = Path(combined_dir)
        self.transforms = get_val_transforms()

        with open(split_json) as f:
            data = json.load(f)
        self.cases = data["val"]

        if DEBUG:
            self.cases = self.cases[:MAX_CASES]

        print(f"[val]   {len(self.cases)} cases from {combined_dir}")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> dict:
        case_name = self.cases[idx]
        case_dir  = self.root / case_name

        vols = []
        for mod in MODALITIES:
            vols.append(load_nii(find_file(case_dir, case_name, mod)))
        image = np.stack(vols, axis=0)

        seg = load_nii(
            find_file(case_dir, case_name, "_seg.nii")
        ).astype(np.uint8)
        seg[seg == 4] = 3

        data   = {"image": image, "label": seg[None]}
        result = self.transforms(data)

        img_shape       = result["image"].shape[1:]
        result["morph"] = torch.zeros(4, *img_shape)
        result["case"]  = case_name
        return result


# ════════════════════════════════════════════════════════════════════
# TEST DATASET
# ════════════════════════════════════════════════════════════════════

class BraTSCombinedTest(Dataset):
    """
    Test dataset — identical to val but reads test split.
    Instantiate only after final model is selected.
    """

    def __init__(self, combined_dir: str, split_json: str):
        self.root       = Path(combined_dir)
        self.transforms = get_val_transforms()

        with open(split_json) as f:
            data = json.load(f)
        self.cases = data["test"]

        print(f"[test]  {len(self.cases)} cases from {combined_dir}")
        print("  ⚠  Do not use for hyperparameter tuning")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> dict:
        case_name = self.cases[idx]
        case_dir  = self.root / case_name

        vols = []
        for mod in MODALITIES:
            vols.append(load_nii(find_file(case_dir, case_name, mod)))
        image = np.stack(vols, axis=0)

        seg = load_nii(
            find_file(case_dir, case_name, "_seg.nii")
        ).astype(np.uint8)
        seg[seg == 4] = 3

        data   = {"image": image, "label": seg[None]}
        result = self.transforms(data)

        img_shape       = result["image"].shape[1:]
        result["morph"] = torch.zeros(4, *img_shape)
        result["case"]  = case_name
        return result