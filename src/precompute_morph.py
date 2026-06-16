"""
precompute_morph_local.py
Precompute morph + boundary maps locally on HP Victus 15.
Tuned for: 16GB RAM, 100GB free disk, Windows, RTX 4050 6GB VRAM.

Saves .morph.pt and .boundary.pt inside each case folder.
Skips cases already cached — safe to rerun if interrupted.

Run from project root:
    python src/precompute_morph_local.py

Demo mode: set DEMO_MODE = True to process only DEMO_N_CASES cases.
This is useful for class demonstrations where full dataset is too large.
"""
import gc
import sys
import time
import torch
import numpy as np
import nibabel as nib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.ndimage import (distance_transform_edt,
                           binary_erosion, binary_dilation)

# ─── CONFIG ──────────────────────────────────────────────────────────
COMBINED_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats_student\data\combined"
SPLIT_JSON   = r"C:\Users\Divine\Desktop\Final_Project\brats_student\data\split.json"
COMPUTE_ALL  = True

# ── Demo mode ─────────────────────────────────────────────────────────
# Set DEMO_MODE = True to process only a small subset for class demos.
# Uses 1 worker and explicit memory cleanup to stay within laptop RAM.
DEMO_MODE    = True
DEMO_N_CASES = 5   # number of cases to process in demo mode
# ─────────────────────────────────────────────────────────────────────

# Victus 15 tuning
# 16GB RAM — keep workers low to avoid memory pressure
# scipy uses ~500MB RAM per worker during distance transform
# 2 workers × 500MB = 1GB peak — safe for 16GB
N_WORKERS    = 1 if DEMO_MODE else 2

# progress save — writes a checkpoint every N cases
# lets you resume if Windows decides to update overnight
CHECKPOINT_EVERY = 100
CHECKPOINT_FILE  = r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\precompute_progress.txt"
# ─────────────────────────────────────────────────────────────────────


# ════════════════════════════════════════════════════════════════════
# FILE UTILITIES
# ════════════════════════════════════════════════════════════════════

def find_seg(case_dir: Path, case_name: str) -> Path:
    for ext in ("", ".gz"):
        f = case_dir / f"{case_name}_seg.nii{ext}"
        if f.exists():
            return f
    raise FileNotFoundError(f"No seg file in {case_dir}")


def load_already_done() -> set:
    """Load set of case names already precomputed from checkpoint file."""
    if not Path(CHECKPOINT_FILE).exists():
        return set()
    with open(CHECKPOINT_FILE) as f:
        return set(line.strip() for line in f if line.strip())


def mark_done(case_name: str):
    """Append case name to checkpoint file."""
    with open(CHECKPOINT_FILE, "a") as f:
        f.write(case_name + "\n")


# ════════════════════════════════════════════════════════════════════
# COMPUTATION
# ════════════════════════════════════════════════════════════════════

def compute_morph_maps(seg: np.ndarray) -> torch.Tensor:
    """
    4-channel morphological guidance tensor.
    seg: (D, H, W) uint8 — labels 0,1,2,3
    Returns: (4, D, H, W) float32 tensor
    """
    mask   = (seg > 0).astype(bool)
    struct = np.ones((3, 3, 3), dtype=bool)

    if mask.sum() == 0:
        return torch.zeros(4, *seg.shape, dtype=torch.float32)

    # ch0 — normalised distance transform
    dist  = distance_transform_edt(mask).astype(np.float32)
    dist /= dist.max() + 1e-8

    # ch1 — eroded mask (structural core)
    eroded   = binary_erosion(
        mask, structure=struct, iterations=2
    ).astype(np.float32)

    # ch2 — dilated mask (boundary zone)
    dilated  = binary_dilation(
        mask, structure=struct, iterations=2
    ).astype(np.float32)

    # ch3 — boundary map (dilation XOR erosion)
    boundary = (
        dilated.astype(bool) ^ eroded.astype(bool)
    ).astype(np.float32)

    return torch.from_numpy(
        np.stack([dist, eroded, dilated, boundary], axis=0)
    )


def compute_boundary_dt(seg: np.ndarray,
                        label: int) -> torch.Tensor:
    """
    Normalised distance transform for one binary region.
    seg  : (D, H, W) uint8
    label: 1=NCR, 2=ED, 3=ET
    Returns: (D, H, W) float32 tensor
    """
    mask = (seg == label).astype(bool)
    if mask.sum() == 0:
        return torch.zeros(seg.shape, dtype=torch.float32)

    dt = distance_transform_edt(mask).astype(np.float32)
    mx = dt.max()
    if mx > 0:
        dt /= mx
    return torch.from_numpy(dt)


# ════════════════════════════════════════════════════════════════════
# PER-CASE WORKER
# ════════════════════════════════════════════════════════════════════

import os
import tempfile

def process_case(case_dir: Path) -> tuple[str, str, float]:
    t0        = time.time()
    case_name = case_dir.name
    morph_path  = case_dir / f"{case_name}.morph.pt"
    bound_path  = case_dir / f"{case_name}.boundary.pt"

    # both exist — skip immediately
    if morph_path.exists() and bound_path.exists():
        return case_name, "skip", 0.0

    try:
        seg_path = find_seg(case_dir, case_name)
    except FileNotFoundError:
        return case_name, "no_seg", 0.0

    try:
        seg = nib.load(str(seg_path)).get_fdata(
            dtype=np.float32).astype(np.uint8)
        seg[seg == 4] = 3

        # ── morph maps ───────────────────────────────────────────────
        if not morph_path.exists():
            morph = compute_morph_maps(seg)
            # atomic save — write to temp file then rename
            # prevents corrupt .pt if two threads write simultaneously
            tmp = morph_path.with_suffix(".tmp")
            torch.save(morph, tmp)
            os.replace(tmp, morph_path)   # atomic on Windows + Linux

        # ── boundary distance transforms ─────────────────────────────
        if not bound_path.exists():
            boundary_maps = {
                label: compute_boundary_dt(seg, label)
                for label in [1, 2, 3]
            }
            tmp = bound_path.with_suffix(".tmp")
            torch.save(boundary_maps, tmp)
            os.replace(tmp, bound_path)

        elapsed = time.time() - t0
        del seg
        gc.collect()
        return case_name, "done", elapsed

    except Exception as e:
        # clean up any partial temp files
        for tmp in case_dir.glob("*.tmp"):
            try:
                tmp.unlink()
            except:
                pass
        return case_name, f"error: {e}", time.time() - t0
    
def process_case_safe(case_dir: Path) -> tuple[str, str, float]:
    """Exception-safe wrapper."""
    try:
        return process_case(case_dir)
    except Exception as e:
        return case_dir.name, f"error: {e}", 0.0


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    import json

    combined = Path(COMBINED_DIR)

    if COMPUTE_ALL:
        cases = sorted([d for d in combined.iterdir() if d.is_dir()])
    else:
        with open(SPLIT_JSON) as f:
            data = json.load(f)
        cases = [combined / name for name in data["train"]
                 if (combined / name).exists()]

    if DEMO_MODE:
        cases = cases[:DEMO_N_CASES]

    # load checkpoint — skip already done cases
    already_done = load_already_done()
    pending      = [c for c in cases
                    if c.name not in already_done
                    and not (
                        (c / f"{c.name}.morph.pt").exists() and
                        (c / f"{c.name}.boundary.pt").exists()
                    )]

    print(f"{'='*60}")
    if DEMO_MODE:
        print(f"  DEMO MODE — {DEMO_N_CASES} cases only")
    print(f"  Precompute Morph + Boundary Maps")
    print(f"  HP Victus 15 — {N_WORKERS} worker(s)")
    print(f"{'='*60}")
    print(f"  Total cases    : {len(cases)}")
    print(f"  Already cached : {len(cases) - len(pending)}")
    print(f"  To process     : {len(pending)}")
    print(f"  Checkpoint     : {CHECKPOINT_FILE}")
    print(f"{'='*60}\n")

    if not pending:
        print("All cases already cached. Nothing to do.")
        return

    # ── estimate time (skipped in demo mode to not waste cases) ───────
    sample_times = []
    if not DEMO_MODE:
        print("Estimating speed on 3 cases...")
        for sample_dir in pending[:3]:
            _, status, elapsed = process_case(sample_dir)
            if status in ("done", "skip"):
                sample_times.append(elapsed)
                print(f"  {sample_dir.name}: {elapsed:.1f}s")
            mark_done(sample_dir.name)

        pending = pending[3:]
        if sample_times:
            avg_time  = sum(sample_times) / len(sample_times)
            total_est = avg_time * len(pending) / N_WORKERS
            hours     = int(total_est // 3600)
            minutes   = int((total_est % 3600) // 60)
            print(f"\n  Avg per case : {avg_time:.1f}s")
            print(f"  Estimated    : {hours}h {minutes}m "
                  f"({N_WORKERS} workers)\n")

    # ── main processing loop ───────────────────────────────────────
    done = skip = no_seg = errors = 0
    completed  = len(sample_times)  # 0 in demo mode, 3 otherwise
    t_start    = time.time()
    times_done = sample_times.copy()

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {
            ex.submit(process_case_safe, case_dir): case_dir
            for case_dir in pending
        }

        for future in as_completed(futures):
            name, status, elapsed = future.result()
            completed += 1

            if status == "done":
                done += 1
                times_done.append(elapsed)
                mark_done(name)
            elif status == "skip":
                skip += 1
                mark_done(name)
            elif status == "no_seg":
                no_seg += 1
                print(f"  SKIP no seg : {name}")
            else:
                errors += 1
                print(f"  ERROR: {name} — {status}")

            # progress report every N cases
            if completed % CHECKPOINT_EVERY == 0 or \
               completed == len(cases):

                elapsed_total = time.time() - t_start
                rate = done / max(elapsed_total, 1)

                if times_done:
                    avg   = sum(times_done) / len(times_done)
                    left  = (len(cases) - completed) * avg / N_WORKERS
                    h     = int(left // 3600)
                    m     = int((left % 3600) // 60)
                    eta   = f"{h}h {m}m remaining"
                else:
                    eta = "estimating..."

                pct = completed / len(cases) * 100
                print(f"  [{completed:>4}/{len(cases)}] "
                      f"{pct:>5.1f}%  "
                      f"done:{done}  skip:{skip}  "
                      f"errors:{errors}  "
                      f"ETA: {eta}")

    # ── final report ──────────────────────────────────────────────
    total_time = time.time() - t_start
    h = int(total_time // 3600)
    m = int((total_time % 3600) // 60)

    print(f"\n{'='*60}")
    print(f"  Precomputation complete")
    print(f"  Time taken : {h}h {m}m")
    print(f"  Done       : {done + len(sample_times)}")
    print(f"  Skipped    : {skip}  (already cached)")
    print(f"  No seg     : {no_seg}")
    print(f"  Errors     : {errors}")
    print(f"{'='*60}")

    if errors == 0:
        print("\n  All cases processed cleanly.")
        print("  Safe to upload to Google Drive.")
    else:
        print(f"\n  {errors} cases failed.")
        print("  Check errors above before uploading.")

    # ── verify output ──────────────────────────────────────────────
    print("\nVerifying cache files...")
    all_cases    = sorted([d for d in combined.iterdir() if d.is_dir()])
    no_morph     = []
    no_boundary  = []

    for case_dir in all_cases:
        name = case_dir.name
        if not (case_dir / f"{name}.morph.pt").exists():
            no_morph.append(name)
        if not (case_dir / f"{name}.boundary.pt").exists():
            no_boundary.append(name)

    print(f"  Missing morph    : {len(no_morph)}")
    print(f"  Missing boundary : {len(no_boundary)}")

    if not no_morph and not no_boundary:
        print("\n  ✓ All cache files verified.")
        print("  Run rclone upload when ready.")
    else:
        print(f"\n  Re-run script to fill missing files.")


if __name__ == "__main__":
    main()