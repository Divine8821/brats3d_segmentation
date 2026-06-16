"""
train.py
Multi-head 3D U-Net training on combined BraTS2020 + BraTS2021.
  - Boundary loss via precomputed DTs (Option 1)
  - Deep supervision (6 outputs in training mode) (Option 3)
  - Real val Dice monitoring with ground truth
  - Early stopping on val Dice with warmup period
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
from torch.utils.data import DataLoader
from monai.inferers import SlidingWindowInferer

from dataset import BraTSCombinedTrain, BraTSCombinedVal
from model   import UNet3D
from losses  import MultiHeadLoss

# ─── CONFIG ──────────────────────────────────────────────────────────
DEBUG        = True

COMBINED_DIR = r"C:\Users\Divine\Desktop\Final_Project\brats_student\data\combined"
SPLIT_JSON   = r"C:\Users\Divine\Desktop\Final_Project\brats_student\data\split.json"
CKPT_DIR     = Path(r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\checkpoints_debug") if DEBUG else Path("checkpoints")
LOG_FILE     = Path(r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\runs\train_multihead.log")
RESUME_CKPT = None   # set to checkpoint path to resume

DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS       = 3    if DEBUG else 200
EARLY_STOP   = 30
WARMUP_EPOCHS= 20   # no early stopping before this epoch
MIN_DELTA    = 0.001
BASE_CH      = 16   if DEBUG else 32
PATCH_SIZE   = (64, 64, 64)  if DEBUG else (128, 128, 128)
MAX_BATCH    = 2    if DEBUG else None
SAVE_EVERY   = 1    if DEBUG else 10
LR           = 1e-4
NUM_WORKERS  = 0    if DEBUG else 8
# ─────────────────────────────────────────────────────────────────────


# ════════════════════════════════════════════════════════════════════
# LOGGING
# ════════════════════════════════════════════════════════════════════

def log(msg: str):
    ts   = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


# ════════════════════════════════════════════════════════════════════
# VAL DICE HELPERS
# ════════════════════════════════════════════════════════════════════

def compute_dice(pred_bin: np.ndarray,
                 gt_bin:   np.ndarray,
                 smooth:   float = 1e-6) -> float:
    inter = (pred_bin & gt_bin).sum()
    denom = pred_bin.sum() + gt_bin.sum()
    if denom == 0:
        return 1.0
    return float(2 * inter + smooth) / float(denom + smooth)


def run_val_dice(model:   torch.nn.Module,
                 val_dl:  DataLoader,
                 device:  str,
                 n_cases: int = 16) -> float:
    """
    Compute mean binary Dice on a subset of val cases.
    Uses SlidingWindowInferer — handles full volumes.
    Returns mean Dice across ED, NCR, ET.
    """
    model.eval()
    inferer = SlidingWindowInferer(
        roi_size      = (64, 64, 64) if DEBUG else (128, 128, 128),
        sw_batch_size = 1,
        overlap       = 0.25,
        mode          = "gaussian",
    )
    all_dice = {"ED": [], "NCR": [], "ET": []}

    with torch.no_grad():
        for i, batch in enumerate(val_dl):
            if i >= n_cases:
                break

            imgs  = batch["image"].to(device)
            morph = batch["morph"].to(device)
            label = batch["label"].squeeze().cpu().numpy().astype(np.uint8)
            case  = batch.get("case", [f"case_{i}"])[0]

            try:
                def fwd(x):
                    m = torch.nn.functional.interpolate(
                        morph,
                        size=x.shape[2:],
                        mode="trilinear",
                        align_corners=False,
                    )
                    # eval mode returns 3 outputs
                    ed, ncr, et = model(x, m)
                    return torch.cat([ed, ncr, et], dim=1)

                pred    = inferer(imgs, fwd)
                p_ed    = (torch.softmax(pred[:, 0:2], 1)[:, 1] > 0.5
                           ).squeeze().cpu().numpy()
                p_ncr   = (torch.softmax(pred[:, 2:4], 1)[:, 1] > 0.5
                           ).squeeze().cpu().numpy()
                p_et    = (torch.softmax(pred[:, 4:6], 1)[:, 1] > 0.5
                           ).squeeze().cpu().numpy()

                d_ed    = compute_dice(p_ed,  label == 2)
                d_ncr   = compute_dice(p_ncr, label == 1)
                d_et    = compute_dice(p_et,  label == 3)

                all_dice["ED"].append(d_ed)
                all_dice["NCR"].append(d_ncr)
                all_dice["ET"].append(d_et)

                log(f"  [val] {case:<30}  "
                    f"ED:{d_ed:.4f}  NCR:{d_ncr:.4f}  ET:{d_et:.4f}")

            except RuntimeError as e:
                log(f"  [val] {case} skipped — {e}")
                torch.cuda.empty_cache()

    if not all_dice["ED"]:
        return 0.0

    m_ed  = float(np.mean(all_dice["ED"]))
    m_ncr = float(np.mean(all_dice["NCR"]))
    m_et  = float(np.mean(all_dice["ET"]))
    mean  = (m_ed + m_ncr + m_et) / 3

    log(f"  [val] mean — ED:{m_ed:.4f}  "
        f"NCR:{m_ncr:.4f}  ET:{m_et:.4f}  "
        f"overall:{mean:.4f}")
    return mean


# ════════════════════════════════════════════════════════════════════
# TRAINING EPOCH
# ════════════════════════════════════════════════════════════════════

def run_epoch(model:      torch.nn.Module,
              loader:     DataLoader,
              criterion:  MultiHeadLoss,
              opt:        torch.optim.Optimizer,
              scaler:     torch.amp.GradScaler,
              device:     str,
              max_batch:  int | None = None,
              train:      bool = True) -> float:

    model.train() if train else model.eval()
    total_loss = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for i, batch in enumerate(loader):
            if max_batch is not None and i >= max_batch:
                log(f"  [debug] stopped after {max_batch} batches")
                break

            imgs   = batch["image"].to(device)
            labels = batch["label"].to(device)
            morph  = batch["morph"].to(device)

            # boundary DTs — move to device if tensor, else None
            dt_ed  = batch["dt_ed"].to(device)
            dt_ncr = batch["dt_ncr"].to(device)
            dt_et  = batch["dt_et"].to(device)

            if train:
                opt.zero_grad()

            with torch.amp.autocast(
                device_type="cuda" if device == "cuda" else "cpu"
            ):
                # training returns 6 outputs (main + aux deep supervision)
                outputs = model(imgs, morph)

                loss, l_ed, l_ncr, l_et = criterion(
                    outputs, labels,
                    dt_ed=dt_ed, dt_ncr=dt_ncr, dt_et=dt_et,
                )

            if train:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            total_loss += loss.item()
            n_batches  += 1

            log(f"  batch {i + 1} — total:{loss.item():.4f}  "
                f"ED:{l_ed.item():.4f}  "
                f"NCR:{l_ncr.item():.4f}  "
                f"ET:{l_et.item():.4f}")

    return total_loss / max(n_batches, 1)


# ════════════════════════════════════════════════════════════════════
# CHECKPOINT
# ════════════════════════════════════════════════════════════════════

def save_checkpoint(path:       Path,
                    epoch:      int,
                    model:      torch.nn.Module,
                    opt:        torch.optim.Optimizer,
                    scaler:     torch.amp.GradScaler,
                    sched:      torch.optim.lr_scheduler._LRScheduler,
                    train_loss: float,
                    val_dice:   float):
    torch.save({
        "epoch":        epoch,
        "model_state":  model.state_dict(),
        "opt_state":    opt.state_dict(),
        "scaler_state": scaler.state_dict(),
        "sched_state":  sched.state_dict(),
        "train_loss":   train_loss,
        "val_dice":     val_dice,
    }, path)
    log(f"  -> checkpoint saved: {path.name}")


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if not RESUME_CKPT and LOG_FILE.exists():
        LOG_FILE.unlink()

    log("=" * 60)
    log(f"  {'DEBUG' if DEBUG else 'FULL'} run  |  "
        f"device:{DEVICE}  |  epochs:{EPOCHS}")
    log("=" * 60)

    if DEVICE == "cuda":
        log(f"  GPU : {torch.cuda.get_device_name(0)}")
        log(f"  VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")
        torch.backends.cudnn.benchmark = True

    # ── datasets ──────────────────────────────────────────────────────
    train_ds = BraTSCombinedTrain(
        combined_dir = COMBINED_DIR,
        split_json   = SPLIT_JSON,
        num_samples  = 1 if DEBUG else 2,
    )
    val_ds = BraTSCombinedVal(
        combined_dir = COMBINED_DIR,
        split_json   = SPLIT_JSON,
    )

    train_dl = DataLoader(
        train_ds,
        batch_size         = 1,
        shuffle            = True,
        num_workers        = NUM_WORKERS,
        pin_memory         = (DEVICE == "cuda"),
        persistent_workers = NUM_WORKERS > 0,
        prefetch_factor    = 4 if NUM_WORKERS > 0 else None,
        #collate_fn = lambda x: x[0][0],  # unpack patch list
    )
    val_dl = DataLoader(
        val_ds,
        batch_size  = 1,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = False,
    )

    # ── model ──────────────────────────────────────────────────────────
    net      = UNet3D(base=BASE_CH).to(DEVICE)
    n_params = sum(p.numel() for p in net.parameters())
    log(f"  Model params : {n_params:,}")

    opt = torch.optim.AdamW(
        net.parameters(), lr=LR, weight_decay=1e-5
    )
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS
    )
    scaler = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))
    crit   = MultiHeadLoss(aux_weight=0.4)

    # ── resume ─────────────────────────────────────────────────────────
    start_epoch   = 1
    best_val_dice = 0.0
    epochs_no_imp = 0

    if RESUME_CKPT and Path(RESUME_CKPT).exists():
        ckpt = torch.load(
            RESUME_CKPT, map_location=DEVICE, weights_only=False
        )
        net.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        sched.load_state_dict(ckpt["sched_state"])
        start_epoch   = ckpt["epoch"] + 1
        best_val_dice = ckpt.get("val_dice", 0.0)
        log(f"  Resumed from epoch {ckpt['epoch']}  "
            f"best val Dice:{best_val_dice:.4f}")
    else:
        log("  Starting fresh training run")

    # ── training loop ──────────────────────────────────────────────────
    for epoch in range(start_epoch, EPOCHS + 1):
        log(f"\n-- Epoch {epoch}/{EPOCHS} "
            f"-------------------------------")

        t0         = time.time()
        train_loss = run_epoch(
            net, train_dl, crit, opt, scaler,
            DEVICE, max_batch=MAX_BATCH, train=True,
        )
        sched.step()

        # ── val Dice ───────────────────────────────────────────────────
        log("  [val] computing Dice...")
        val_dice = run_val_dice(
            net, val_dl, DEVICE,
            n_cases=2 if DEBUG else 16,
        )

        elapsed = time.time() - t0
        log(f"  train loss:{train_loss:.4f}  "
            f"val Dice:{val_dice:.4f}  "
            f"time:{elapsed:.1f}s")

        # ── best model save ────────────────────────────────────────────
        if val_dice > best_val_dice + MIN_DELTA:
            best_val_dice = val_dice
            epochs_no_imp = 0
            save_checkpoint(
                CKPT_DIR / "best_model.pt",
                epoch, net, opt, scaler, sched,
                train_loss, val_dice,
            )
            log(f"  new best val Dice:{best_val_dice:.4f}")
        else:
            if epoch > WARMUP_EPOCHS:
                epochs_no_imp += 1
                log(f"  no improvement "
                    f"{epochs_no_imp}/{EARLY_STOP}")
                if epochs_no_imp >= EARLY_STOP:
                    log(f"  Early stopping at epoch {epoch}")
                    break
            else:
                log(f"  [warmup] epoch {epoch}/{WARMUP_EPOCHS} "
                    f"— early stopping paused")

        # ── periodic checkpoint ────────────────────────────────────────
        if epoch % SAVE_EVERY == 0:
            save_checkpoint(
                CKPT_DIR / f"model_epoch_{epoch:03d}.pt",
                epoch, net, opt, scaler, sched,
                train_loss, val_dice,
            )

    log("\n" + "=" * 60)
    log("Training complete.")
    log(f"Best val Dice : {best_val_dice:.4f}")
    log(f"Checkpoints   : {CKPT_DIR}")
    log("=" * 60)


if __name__ == "__main__":
    main()