"""
check_leakage_v2.py
Content-based deduplication check across train/val/test splits.

BraTS2021 reuses many patient scans from BraTS2018/2019/2020 under DIFFERENT
case IDs. An ID-based split check (train ∩ val ∩ test == 0) cannot detect
this — the same underlying scan can appear in both train and test sets with
different filenames.

This script hashes actual voxel data (not filenames or headers) to detect
cross-split duplicates with certainty.

Improvements over v1:
  - Multi-modal near-duplicate fingerprinting (all 4 modalities)
  - Lower near-duplicate threshold (0.98) for better recall
  - Larger downsample size (64³) for more discriminative fingerprints
  - Within-train duplicate detection for effective sample size reporting
  - Within-val duplicate detection
  - Vectorized similarity computation (10-50x faster)
  - Multiple threshold reporting (0.98, 0.99, 0.995)
  - Validation set leakage explicitly reported

Runs on CPU — no GPU required. ~20-40 min for 1620 cases.

Usage:
    python check_leakage_v2.py

Outputs:
    /workspace/analysis/leakage_v2/
        case_hashes.csv             — one row per case with its hash
        leakage_report.txt          — summary of any duplicates found
        duplicate_pairs.csv         — exact case pairs that collide (if any)
        within_train_duplicates.csv — duplicates within training set
        effective_dataset_summary.csv — true unique counts per split
"""
from __future__ import annotations
import sys
import json
import csv
import hashlib
import time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

# ─── CONFIG ──────────────────────────────────────────────────────────
COMBINED_DIR = "C:/Users/Divine/Desktop/Final_Project/brats3d_segmentation/data/combined"
SPLIT_JSON   = "C:/Users/Divine/Desktop/Final_Project/brats3d_segmentation/data/split.json"
OUTPUT_DIR   = "C:/Users/Divine/Desktop/Final_Project/brats3d_segmentation/analysis/leakagev2"

# Modalities for exact hash fingerprint
MODALITIES = ["_flair.nii", "_t1.nii", "_t1ce.nii", "_t2.nii"]

# Near-duplicate settings
NEAR_DUP_CHECK = True
NEAR_DUP_SIZE = 64  # downsample to 64^3 (more discriminative than 32^3)
NEAR_DUP_THRESHOLDS = [0.980, 0.990, 0.995]  # report at multiple levels
NEAR_DUP_PRIMARY_THRESH = 0.980  # primary threshold for flagging

# Use all 4 modalities for near-duplicate fingerprint
NEAR_DUP_MULTIMODAL = True
# ─────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_file(directory: Path, name: str, suffix: str) -> Path | None:
    for ext in ("", ".gz"):
        f = directory / f"{name}{suffix}{ext}"
        if f.exists():
            return f
    return None


# ════════════════════════════════════════════════════════════════════
# EXACT HASH FINGERPRINT
# ════════════════════════════════════════════════════════════════════

def file_hash(path: Path) -> str:
    """
    MD5 hash of voxel data only (not header/affine metadata).
    Uses raw bytes from disk-stored array to avoid floating point
    inconsistencies from get_fdata() conversion.
    """
    img = nib.load(str(path))
    # Use dataobj to get raw stored bytes — avoids float conversion noise
    # This is more robust than get_fdata + round
    try:
        raw_data = np.asarray(img.dataobj)
        # Still round to handle minor precision differences across saves
        if raw_data.dtype in (np.float32, np.float64):
            raw_data = np.round(raw_data.astype(np.float32), 2)
        return hashlib.md5(raw_data.tobytes()).hexdigest()
    except Exception:
        # Fallback to get_fdata if dataobj fails
        data = img.get_fdata(dtype=np.float32)
        data = np.round(data, 2)
        return hashlib.md5(data.tobytes()).hexdigest()


def case_fingerprint(case_dir: Path, case_name: str,
                     modalities: list) -> str | None:
    """
    Combined hash across all modalities for one case.
    Returns None if any required file is missing.
    """
    hashes = []
    for suffix in modalities:
        f = find_file(case_dir, case_name, suffix)
        if f is None:
            return None
        hashes.append(file_hash(f))
    combined = "".join(hashes)
    return hashlib.md5(combined.encode()).hexdigest()


# ════════════════════════════════════════════════════════════════════
# NEAR-DUPLICATE FINGERPRINT (downsampled correlation, multi-modal)
# ════════════════════════════════════════════════════════════════════

def downsampled_vector(case_dir: Path, case_name: str,
                       size: int = 64,
                       multimodal: bool = True) -> np.ndarray | None:
    """
    Load modalities, downsample to a fixed cube, concatenate, flatten
    and L2-normalise. Multi-modal fingerprint is far more discriminative
    than single-modality.
    """
    modalities_to_use = MODALITIES if multimodal else ["_flair.nii"]
    vectors = []

    for suffix in modalities_to_use:
        f = find_file(case_dir, case_name, suffix)
        if f is None:
            return None

        img = nib.load(str(f))
        data = img.get_fdata(dtype=np.float32)

        # Downsample to fixed size
        factors = tuple(size / s for s in data.shape)
        small = zoom(data, factors, order=1)
        vectors.append(small.flatten())

    combined = np.concatenate(vectors)
    norm = np.linalg.norm(combined)
    if norm > 0:
        combined = combined / norm
    return combined.astype(np.float32)


# ════════════════════════════════════════════════════════════════════
# VECTORIZED SIMILARITY COMPUTATION
# ════════════════════════════════════════════════════════════════════

def find_near_duplicates_vectorized(
    group_a: list[tuple[str, np.ndarray]],
    group_b: list[tuple[str, np.ndarray]],
    threshold: float
) -> list[tuple[str, str, float]]:
    """
    Vectorized cosine similarity between two groups.
    Returns list of (name_a, name_b, similarity) above threshold.
    """
    if not group_a or not group_b:
        return []

    names_a = [name for name, _ in group_a]
    names_b = [name for name, _ in group_b]

    matrix_a = np.stack([vec for _, vec in group_a])  # (N, D)
    matrix_b = np.stack([vec for _, vec in group_b])  # (M, D)

    # Cosine similarity matrix (vectors are already L2-normalized)
    sim_matrix = matrix_a @ matrix_b.T  # (N, M)

    # Find pairs above threshold
    matches = np.argwhere(sim_matrix >= threshold)
    results = []
    for idx_a, idx_b in matches:
        sim = float(sim_matrix[idx_a, idx_b])
        results.append((names_a[idx_a], names_b[idx_b], sim))

    return results


def find_within_group_duplicates(
    group: list[tuple[str, np.ndarray]],
    threshold: float
) -> list[tuple[str, str, float]]:
    """
    Find near-duplicates within a single group (e.g., within train set).
    """
    if len(group) < 2:
        return []

    names = [name for name, _ in group]
    matrix = np.stack([vec for _, vec in group])  # (N, D)

    # Self-similarity matrix
    sim_matrix = matrix @ matrix.T  # (N, N)

    # Zero out diagonal and lower triangle (avoid self-match and duplicates)
    np.fill_diagonal(sim_matrix, 0.0)
    sim_matrix = np.triu(sim_matrix)

    # Find pairs above threshold
    matches = np.argwhere(sim_matrix >= threshold)
    results = []
    for idx_a, idx_b in matches:
        sim = float(sim_matrix[idx_a, idx_b])
        results.append((names[idx_a], names[idx_b], sim))

    return results


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    with open(SPLIT_JSON) as f:
        split = json.load(f)

    combined = Path(COMBINED_DIR)

    # Build case → split label map
    case_split = {}
    for split_name in ["train", "val", "test"]:
        for name in split[split_name]:
            case_split[name] = split_name

    all_cases = list(case_split.keys())

    log(f"{'=' * 70}")
    log(f"  Cross-Split Leakage Check v2 (Improved)")
    log(f"{'=' * 70}")
    log(f"  Total cases         : {len(all_cases)}")
    log(f"  Train/Val/Test      : {len(split['train'])}/{len(split['val'])}/{len(split['test'])}")
    log(f"  Exact hash          : All 4 modalities, round(2)")
    log(f"  Near-dup check      : {NEAR_DUP_CHECK}")
    log(f"  Near-dup modalities : {'All 4' if NEAR_DUP_MULTIMODAL else 'FLAIR only'}")
    log(f"  Near-dup size       : {NEAR_DUP_SIZE}³")
    log(f"  Near-dup thresholds : {NEAR_DUP_THRESHOLDS}")
    log(f"  Primary threshold   : {NEAR_DUP_PRIMARY_THRESH}")
    log(f"  Output              : {OUTPUT_DIR}")
    log(f"{'=' * 70}\n")

    # ══════════════════════════════════════════════════════════════════
    # PASS 1: EXACT HASH FINGERPRINTS
    # ══════════════════════════════════════════════════════════════════
    log("PASS 1: Computing exact hash fingerprints...")
    hash_to_cases = defaultdict(list)
    case_hashes = {}
    missing_cases = []

    t0 = time.time()
    for i, case_name in enumerate(all_cases):
        case_dir = combined / case_name
        fp = case_fingerprint(case_dir, case_name, MODALITIES)

        if fp is None:
            missing_cases.append(case_name)
            continue

        case_hashes[case_name] = fp
        hash_to_cases[fp].append(case_name)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remain = (len(all_cases) - i - 1) / rate
            log(f"  [{i + 1}/{len(all_cases)}] hashed  "
                f"({rate:.1f} cases/s, ~{remain / 60:.1f} min remaining)")

    log(f"\n  Hashing complete: {len(case_hashes)} cases hashed, "
        f"{len(missing_cases)} missing files")

    # Save all case hashes
    hash_csv = Path(OUTPUT_DIR) / "case_hashes.csv"
    with open(hash_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "split", "hash"])
        for name, h in case_hashes.items():
            writer.writerow([name, case_split[name], h])
    log(f"  Saved → {hash_csv}")

    # ── Find exact duplicate groups ──────────────────────────────────
    exact_dup_groups = {h: names for h, names in hash_to_cases.items()
                       if len(names) > 1}

    log(f"\n{'=' * 70}")
    log(f"  EXACT DUPLICATE RESULTS")
    log(f"{'=' * 70}")
    log(f"  Total duplicate groups (any split): {len(exact_dup_groups)}")

    # Categorize exact duplicates
    exact_cross_split = []
    exact_within_train = []
    exact_within_val = []
    exact_within_test = []

    for h, names in exact_dup_groups.items():
        splits_involved = set(case_split[n] for n in names)
        if len(splits_involved) > 1:
            exact_cross_split.append((h, names, splits_involved))
        else:
            the_split = list(splits_involved)[0]
            if the_split == "train":
                exact_within_train.append((h, names))
            elif the_split == "val":
                exact_within_val.append((h, names))
            elif the_split == "test":
                exact_within_test.append((h, names))

    log(f"  Cross-split exact duplicates : {len(exact_cross_split)}")
    log(f"  Within-train exact duplicates: {len(exact_within_train)}")
    log(f"  Within-val exact duplicates  : {len(exact_within_val)}")
    log(f"  Within-test exact duplicates : {len(exact_within_test)}")

    if exact_cross_split:
        log(f"\n  ⚠ CROSS-SPLIT EXACT DUPLICATES:")
        for h, names, splits_involved in exact_cross_split[:20]:  # show first 20
            log(f"    Group (hash={h[:12]}...):")
            for n in names:
                log(f"      {n:<35} [{case_split[n]}]")
        if len(exact_cross_split) > 20:
            log(f"    ... and {len(exact_cross_split) - 20} more groups")
    else:
        log("  No exact cross-split duplicates found.")

    if exact_within_train:
        log(f"\n  ⚠ WITHIN-TRAIN EXACT DUPLICATES ({len(exact_within_train)} groups):")
        for h, names in exact_within_train[:10]:
            log(f"    {' ↔ '.join(names)}")
        if len(exact_within_train) > 10:
            log(f"    ... and {len(exact_within_train) - 10} more groups")

    # ══════════════════════════════════════════════════════════════════
    # PASS 2: NEAR-DUPLICATE CHECK
    # ══════════════════════════════════════════════════════════════════
    near_dup_results = {}  # threshold -> list of pairs

    if NEAR_DUP_CHECK:
        log(f"\n{'=' * 70}")
        log(f"  PASS 2: NEAR-DUPLICATE CHECK")
        log(f"{'=' * 70}")
        log(f"  Computing {NEAR_DUP_SIZE}³ × "
            f"{'4 modalities' if NEAR_DUP_MULTIMODAL else '1 modality'} "
            f"fingerprints...")

        vectors = {}
        t1 = time.time()
        for i, case_name in enumerate(all_cases):
            case_dir = combined / case_name
            vec = downsampled_vector(
                case_dir, case_name,
                size=NEAR_DUP_SIZE,
                multimodal=NEAR_DUP_MULTIMODAL
            )
            if vec is not None:
                vectors[case_name] = vec

            if (i + 1) % 100 == 0:
                elapsed = time.time() - t1
                rate = (i + 1) / elapsed
                remain = (len(all_cases) - i - 1) / rate
                log(f"    [{i + 1}/{len(all_cases)}] "
                    f"({rate:.1f} cases/s, ~{remain / 60:.1f} min remaining)")

        log(f"  Fingerprints ready: {len(vectors)} cases "
            f"({time.time() - t1:.0f}s)")

        # Organize by split
        split_groups = defaultdict(list)
        for name, vec in vectors.items():
            split_groups[case_split[name]].append((name, vec))

        log(f"  Split sizes: train={len(split_groups['train'])}, "
            f"val={len(split_groups['val'])}, "
            f"test={len(split_groups['test'])}")

        # ── Cross-split near-duplicate check ─────────────────────────
        cross_pairs = [
            ("train", "test"),
            ("train", "val"),
            ("val", "test"),
        ]

        for threshold in NEAR_DUP_THRESHOLDS:
            log(f"\n  --- Threshold = {threshold} ---")
            all_near_dups = []

            for split_a, split_b in cross_pairs:
                group_a = split_groups[split_a]
                group_b = split_groups[split_b]

                log(f"    Checking {split_a} ({len(group_a)}) vs "
                    f"{split_b} ({len(group_b)})...")

                t_check = time.time()
                matches = find_near_duplicates_vectorized(
                    group_a, group_b, threshold
                )
                elapsed_check = time.time() - t_check

                for name_a, name_b, sim in matches:
                    all_near_dups.append(
                        (name_a, split_a, name_b, split_b, sim))

                log(f"      Found {len(matches)} pairs ({elapsed_check:.1f}s)")

            near_dup_results[threshold] = all_near_dups
            log(f"    Total cross-split near-duplicates at {threshold}: "
                f"{len(all_near_dups)}")

        # ── Within-train near-duplicate check ────────────────────────
        log(f"\n  --- Within-Train Near-Duplicate Check "
            f"(threshold={NEAR_DUP_PRIMARY_THRESH}) ---")
        t_within = time.time()
        within_train_near = find_within_group_duplicates(
            split_groups["train"], NEAR_DUP_PRIMARY_THRESH
        )
        log(f"    Within-train near-duplicates: {len(within_train_near)} "
            f"({time.time() - t_within:.1f}s)")

        # ── Within-val near-duplicate check ──────────────────────────
        log(f"\n  --- Within-Val Near-Duplicate Check "
            f"(threshold={NEAR_DUP_PRIMARY_THRESH}) ---")
        within_val_near = find_within_group_duplicates(
            split_groups["val"], NEAR_DUP_PRIMARY_THRESH
        )
        log(f"    Within-val near-duplicates: {len(within_val_near)}")

    # ══════════════════════════════════════════════════════════════════
    # EFFECTIVE DATASET SIZE CALCULATION
    # ══════════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log(f"  EFFECTIVE DATASET SIZE")
    log(f"{'=' * 70}")

    # Count unique hashes per split
    split_unique_hashes = defaultdict(set)
    for name, h in case_hashes.items():
        split_unique_hashes[case_split[name]].add(h)

    nominal_train = len(split["train"])
    nominal_val = len(split["val"])
    nominal_test = len(split["test"])
    effective_train = len(split_unique_hashes["train"])
    effective_val = len(split_unique_hashes["val"])
    effective_test = len(split_unique_hashes["test"])

    log(f"  {'Split':<10} {'Nominal':<10} {'Unique (exact)':<16} {'Duplicates':<12}")
    log(f"  {'─' * 48}")
    log(f"  {'Train':<10} {nominal_train:<10} {effective_train:<16} "
        f"{nominal_train - effective_train:<12}")
    log(f"  {'Val':<10} {nominal_val:<10} {effective_val:<16} "
        f"{nominal_val - effective_val:<12}")
    log(f"  {'Test':<10} {nominal_test:<10} {effective_test:<16} "
        f"{nominal_test - effective_test:<12}")
    log(f"  {'─' * 48}")
    log(f"  {'TOTAL':<10} {nominal_train + nominal_val + nominal_test:<10} "
        f"{effective_train + effective_val + effective_test:<16} "
        f"{(nominal_train + nominal_val + nominal_test) - (effective_train + effective_val + effective_test):<12}")

    # Cross-split contamination summary
    primary_near_dups = near_dup_results.get(NEAR_DUP_PRIMARY_THRESH, [])

    # Count contaminated test cases (appear in train or val)
    contaminated_test_cases = set()
    contaminated_val_cases = set()
    for name_a, split_a, name_b, split_b, sim in primary_near_dups:
        if split_b == "test":
            contaminated_test_cases.add(name_b)
        elif split_a == "test":
            contaminated_test_cases.add(name_a)
        if split_b == "val":
            contaminated_val_cases.add(name_b)
        elif split_a == "val":
            contaminated_val_cases.add(name_a)

    # Also add exact cross-split duplicates
    for h, names, splits_involved in exact_cross_split:
        for n in names:
            if case_split[n] == "test":
                contaminated_test_cases.add(n)
            elif case_split[n] == "val":
                contaminated_val_cases.add(n)

    clean_test = nominal_test - len(contaminated_test_cases)
    clean_val = nominal_val - len(contaminated_val_cases)

    log(f"\n  CONTAMINATION SUMMARY (threshold={NEAR_DUP_PRIMARY_THRESH}):")
    log(f"    Test cases contaminated  : {len(contaminated_test_cases)}/{nominal_test} "
        f"({100 * len(contaminated_test_cases) / nominal_test:.1f}%)")
    log(f"    Test cases clean         : {clean_test}/{nominal_test} "
        f"({100 * clean_test / nominal_test:.1f}%)")
    log(f"    Val cases contaminated   : {len(contaminated_val_cases)}/{nominal_val} "
        f"({100 * len(contaminated_val_cases) / nominal_val:.1f}%)")
    log(f"    Val cases clean          : {clean_val}/{nominal_val} "
        f"({100 * clean_val / nominal_val:.1f}%)")

    # ══════════════════════════════════════════════════════════════════
    # SAVE OUTPUTS
    # ══════════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log(f"  SAVING OUTPUTS")
    log(f"{'=' * 70}")

    # 1. Duplicate pairs CSV (all types)
    dup_csv = Path(OUTPUT_DIR) / "duplicate_pairs.csv"
    with open(dup_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["type", "case_a", "split_a",
                         "case_b", "split_b", "similarity", "threshold"])

        # Exact cross-split
        for h, names, splits_involved in exact_cross_split:
            for j in range(len(names)):
                for k in range(j + 1, len(names)):
                    writer.writerow([
                        "exact_cross", names[j], case_split[names[j]],
                        names[k], case_split[names[k]], 1.0, "exact"
                    ])

        # Near-duplicate cross-split (at primary threshold)
        for name_a, split_a, name_b, split_b, sim in primary_near_dups:
            writer.writerow([
                "near_cross", name_a, split_a,
                name_b, split_b, f"{sim:.6f}", NEAR_DUP_PRIMARY_THRESH
            ])

    log(f"  Saved → {dup_csv}")

    # 2. Within-train duplicates
    within_train_csv = Path(OUTPUT_DIR) / "within_train_duplicates.csv"
    with open(within_train_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["type", "case_a", "case_b", "similarity"])

        # Exact within-train
        for h, names in exact_within_train:
            for j in range(len(names)):
                for k in range(j + 1, len(names)):
                    writer.writerow(["exact", names[j], names[k], 1.0])

        # Near within-train
        if NEAR_DUP_CHECK:
            for name_a, name_b, sim in within_train_near:
                writer.writerow(["near", name_a, name_b, f"{sim:.6f}"])

    log(f"  Saved → {within_train_csv}")

    # 3. Effective dataset summary
    summary_csv = Path(OUTPUT_DIR) / "effective_dataset_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "nominal_count", "unique_exact",
                         "contaminated_from_other_splits", "clean_count"])
        writer.writerow(["train", nominal_train, effective_train, "N/A",
                         effective_train])
        writer.writerow(["val", nominal_val, effective_val,
                         len(contaminated_val_cases), clean_val])
        writer.writerow(["test", nominal_test, effective_test,
                         len(contaminated_test_cases), clean_test])
    log(f"  Saved → {summary_csv}")

    # 4. Contaminated case lists (for evaluation script)
    contam_test_file = Path(OUTPUT_DIR) / "contaminated_test_cases.txt"
    with open(contam_test_file, "w") as f:
        for name in sorted(contaminated_test_cases):
            f.write(f"{name}\n")
    log(f"  Saved → {contam_test_file} ({len(contaminated_test_cases)} cases)")

    contam_val_file = Path(OUTPUT_DIR) / "contaminated_val_cases.txt"
    with open(contam_val_file, "w") as f:
        for name in sorted(contaminated_val_cases):
            f.write(f"{name}\n")
    log(f"  Saved → {contam_val_file} ({len(contaminated_val_cases)} cases)")

    clean_test_file = Path(OUTPUT_DIR) / "clean_test_cases.txt"
    with open(clean_test_file, "w") as f:
        for name in sorted(set(split["test"]) - contaminated_test_cases):
            f.write(f"{name}\n")
    log(f"  Saved → {clean_test_file} ({clean_test} cases)")

    # 5. Multi-threshold near-duplicate report
    if NEAR_DUP_CHECK:
        threshold_csv = Path(OUTPUT_DIR) / "near_dup_by_threshold.csv"
        with open(threshold_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["threshold", "cross_split_pairs",
                             "unique_test_contaminated",
                             "unique_val_contaminated"])
            for thresh in NEAR_DUP_THRESHOLDS:
                pairs = near_dup_results.get(thresh, [])
                test_contam = set()
                val_contam = set()
                for na, sa, nb, sb, sim in pairs:
                    if sb == "test":
                        test_contam.add(nb)
                    elif sa == "test":
                        test_contam.add(na)
                    if sb == "val":
                        val_contam.add(nb)
                    elif sa == "val":
                        val_contam.add(na)
                writer.writerow([thresh, len(pairs),
                                 len(test_contam), len(val_contam)])
        log(f"  Saved -> {threshold_csv}")

    # ══════════════════════════════════════════════════════════════════
    # FINAL REPORT
    # ══════════════════════════════════════════
        f.write(f"Date                        : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total cases checked         : {len(all_cases)}\n")
        f.write(f"Cases successfully hashed   : {len(case_hashes)}\n")
        f.write(f"Missing/unreadable cases    : {len(missing_cases)}\n")
        f.write(f"Total runtime               : {total_time / 60:.1f} min\n\n")

        f.write("EXACT HASH RESULTS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Cross-split exact duplicates    : {len(exact_cross_split)}\n")
        f.write(f"Within-train exact duplicates   : {len(exact_within_train)}\n")
        f.write(f"Within-val exact duplicates     : {len(exact_within_val)}\n")
        f.write(f"Within-test exact duplicates    : {len(exact_within_test)}\n\n")

        if NEAR_DUP_CHECK:
            f.write("NEAR-DUPLICATE RESULTS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Fingerprint size    : {NEAR_DUP_SIZE}³\n")
            f.write(f"Modalities used     : {'All 4' if NEAR_DUP_MULTIMODAL else 'FLAIR only'}\n")
            f.write(f"Within-train near-dups (>={NEAR_DUP_PRIMARY_THRESH}): "
                    f"{len(within_train_near)}\n\n")

            f.write("Cross-split near-duplicates by threshold:\n")
            for thresh in NEAR_DUP_THRESHOLDS:
                pairs = near_dup_results.get(thresh, [])
                f.write(f"  threshold={thresh}: {len(pairs)} pairs\n")
            f.write("\n")

        f.write("EFFECTIVE DATASET SIZE\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'Split':<10} {'Nominal':<10} {'Effective':<12} {'Lost':<8}\n")
        f.write(f"{'Train':<10} {nominal_train:<10} {effective_train:<12} "
                f"{nominal_train - effective_train:<8}\n")
        f.write(f"{'Val':<10} {nominal_val:<10} {effective_val:<12} "
                f"{nominal_val - effective_val:<8}\n")
        f.write(f"{'Test':<10} {nominal_test:<10} {effective_test:<12} "
                f"{nominal_test - effective_test:<8}\n\n")

        f.write("CONTAMINATION SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"Primary threshold           : {NEAR_DUP_PRIMARY_THRESH}\n")
        f.write(f"Test cases contaminated     : {len(contaminated_test_cases)}/{nominal_test} "
                f"({100 * len(contaminated_test_cases) / nominal_test:.1f}%)\n")
        f.write(f"Test cases clean            : {clean_test}/{nominal_test} "
                f"({100 * clean_test / nominal_test:.1f}%)\n")
        f.write(f"Val cases contaminated      : {len(contaminated_val_cases)}/{nominal_val} "
                f"({100 * len(contaminated_val_cases) / nominal_val:.1f}%)\n")
        f.write(f"Val cases clean             : {clean_val}/{nominal_val} "
                f"({100 * clean_val / nominal_val:.1f}%)\n\n")

        if not exact_cross_split and not primary_near_dups:
            f.write("CONCLUSION: No data leakage detected.\n")
            f.write("Train, validation, and test splits contain no "
                    "overlapping scans.\n")
        else:
            f.write("CONCLUSION: DATA LEAKAGE DETECTED.\n")
            f.write(f"  - {len(contaminated_test_cases)} test cases have "
                    f"duplicates in training/validation sets.\n")
            f.write(f"  - {len(contaminated_val_cases)} validation cases have "
                    f"duplicates in training set.\n")
            f.write(f"  - Primary results should be reported on the "
                    f"{clean_test}-case clean test subset.\n")
            f.write(f"  - Model selection validity is compromised if val "
                    f"leakage is significant.\n")
            f.write(f"\nSee duplicate_pairs.csv and contaminated_*_cases.txt "
                    f"for full details.\n")

    log(f"\n{'=' * 70}")
    log(f"  FINAL SUMMARY")
    log(f"{'=' * 70}")
    log(f"  Exact cross-split duplicates  : {len(exact_cross_split)}")
    log(f"  Within-train duplicates       : {len(exact_within_train)} (exact) "
        f"+ {len(within_train_near) if NEAR_DUP_CHECK else 0} (near)")
    log(f"  Near-dup cross-split (≥{NEAR_DUP_PRIMARY_THRESH}) : "
        f"{len(primary_near_dups)}")
    log(f"  Contaminated test cases       : {len(contaminated_test_cases)}/{nominal_test}")
    log(f"  Clean test cases              : {clean_test}/{nominal_test}")
    log(f"  Contaminated val cases        : {len(contaminated_val_cases)}/{nominal_val}")
    log(f"  Total runtime                 : {total_time / 60:.1f} min")
    log(f"\n  Report -> {report_path}")
    log(f"  Pairs  -> {dup_csv}")
    log(f"  Clean test list -> {clean_test_file}")
    log(f"{'=' * 70}")

    if missing_cases:
        log(f"\n  ⚠ Missing cases ({len(missing_cases)}):")
        for mc in missing_cases[:10]:
            log(f"    {mc}")
        if len(missing_cases) > 10:
            log(f"    ... and {len(missing_cases) - 10} more")


if __name__ == "__main__":
    main()
