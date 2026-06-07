"""
split_combined_gt.py
Stratified patient-level split across BraTS2020 + BraTS2021.
All cases have ground truth. Official val set discarded.

70% train / 15% val / 15% test
"""
import json
import random
import numpy as np
from pathlib import Path

# ─── CONFIG ──────────────────────────────────────────────────────────
BRATS20_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\train"       # 369 cases with GT
BRATS21_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\brats2021"   # 1251 cases with GT
COMBINED_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\combined"   # symlinks or copies
SAVE_PATH    = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\split.json"
TRAIN_FRAC   = 0.70
VAL_FRAC     = 0.15
TEST_FRAC    = 0.15
SEED         = 42
# ─────────────────────────────────────────────────────────────────────

random.seed(SEED)
np.random.seed(SEED)

# collect cases that actually have a seg file
def get_cases_with_gt(data_dir, glob_pattern, seg_suffix):
    cases = []
    for d in sorted(Path(data_dir).glob(glob_pattern)):
        if not d.is_dir():
            continue
        has_seg = (
            len(list(d.glob(f"*{seg_suffix}.nii.gz"))) > 0 or
            len(list(d.glob(f"*{seg_suffix}.nii")))    > 0
        )
        if has_seg:
            cases.append(d.name)
    return cases

brats20 = get_cases_with_gt(COMBINED_DIR, "BraTS20_Training_*", "_seg")
brats21 = get_cases_with_gt(COMBINED_DIR, "BraTS2021_*",        "_seg")

print(f"BraTS2020 cases with GT : {len(brats20)}")
print(f"BraTS2021 cases with GT : {len(brats21)}")
print(f"Total                   : {len(brats20) + len(brats21)}")

def stratified_split(cases, train_f, val_f, seed):
    """Split one list maintaining proportions."""
    rng = random.Random(seed)
    c   = cases.copy()
    rng.shuffle(c)
    n       = len(c)
    n_train = int(n * train_f)
    n_val   = int(n * val_f)
    return c[:n_train], c[n_train:n_train+n_val], c[n_train+n_val:]

# split each dataset with same proportions
tr20, v20, te20 = stratified_split(brats20, TRAIN_FRAC, VAL_FRAC, SEED)
tr21, v21, te21 = stratified_split(brats21, TRAIN_FRAC, VAL_FRAC, SEED)

# combine and shuffle
train = tr20 + tr21;  random.shuffle(train)
val   = v20  + v21;   random.shuffle(val)
test  = te20 + te21;  random.shuffle(test)

print(f"\nTrain : {len(train):>4} cases  "
      f"({len(tr20)} BraTS20 + {len(tr21)} BraTS21)")
print(f"Val   : {len(val):>4} cases  "
      f"({len(v20)} BraTS20 + {len(v21)} BraTS21)")
print(f"Test  : {len(test):>4} cases  "
      f"({len(te20)} BraTS20 + {len(te21)} BraTS21)")

# verify no overlap and full coverage
assert not (set(train) & set(val)),  "Train/Val overlap"
assert not (set(train) & set(test)), "Train/Test overlap"
assert not (set(val)   & set(test)), "Val/Test overlap"
total_in_split = len(train) + len(val) + len(test)
total_cases    = len(brats20) + len(brats21)
assert total_in_split == total_cases, \
    f"Missing cases: {total_cases} total but {total_in_split} in split"
print(f"\nAll {total_cases} cases accounted for ✓")
print("No overlap between splits ✓")

split = {
    "seed":        SEED,
    "total":       total_cases,
    "train_frac":  TRAIN_FRAC,
    "val_frac":    VAL_FRAC,
    "test_frac":   TEST_FRAC,
    "train":       train,
    "val":         val,
    "test":        test,
    "sources": {
        "brats2020": {"total": len(brats20),
                      "train": len(tr20),
                      "val":   len(v20),
                      "test":  len(te20)},
        "brats2021": {"total": len(brats21),
                      "train": len(tr21),
                      "val":   len(v21),
                      "test":  len(te21)},
    }
}

with open(SAVE_PATH, "w") as f:
    json.dump(split, f, indent=2)

print(f"\nSplit saved → {SAVE_PATH}")
print("Commit split.json to Git before training.")