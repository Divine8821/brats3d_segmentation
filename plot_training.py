"""
Extracts best_model.pt parameters and plots training progression from the log.
"""
import re
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── 1. Checkpoint info ────────────────────────────────────────────────
ckpt_path = Path("checkpoints/best_model.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

epoch      = ckpt["epoch"]
val_dice   = ckpt["val_dice"]
train_loss = ckpt["train_loss"]
total_params = sum(v.numel() for v in ckpt["model_state"].values())
opt_pg     = ckpt["opt_state"]["param_groups"][0]
lr         = opt_pg["lr"]
wd         = opt_pg["weight_decay"]

print("=" * 55)
print("  best_model.pt — Checkpoint Summary")
print("=" * 55)
print(f"  Saved at epoch   : {epoch}")
print(f"  Val Dice (best)  : {val_dice:.4f}")
print(f"  Train loss       : {train_loss:.4f}")
print(f"  Total parameters : {total_params:,}")
print(f"  LR at save       : {lr:.6e}")
print(f"  Weight decay     : {wd:.0e}")
print("=" * 55)

# ── 2. Parse log ──────────────────────────────────────────────────────
log_path = Path("runs/train_multihead.log")

ep_pat   = re.compile(r"── Epoch (\d+)/\d+")
sum_pat  = re.compile(r"train loss:([\d.]+)\s+val Dice:([\d.]+)\s+time:([\d.]+)s")
best_pat = re.compile(r"new best val Dice:([\d.]+)")

records      = []
best_epochs  = []
current_ep   = None

with open(log_path, "rb") as f:
    content = f.read()

content = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
lines   = content.decode("utf-8", errors="replace").split("\n")

for line in lines:
    m = ep_pat.search(line)
    if m:
        current_ep = int(m.group(1))
    m = sum_pat.search(line)
    if m and current_ep is not None:
        records.append({
            "epoch":      current_ep,
            "train_loss": float(m.group(1)),
            "val_dice":   float(m.group(2)),
        })
    m = best_pat.search(line)
    if m and current_ep is not None:
        best_epochs.append(current_ep)

# deduplicate per epoch
seen = {}
for r in records:
    seen[r["epoch"]] = r
records = [seen[k] for k in sorted(seen)]

epochs_x   = [r["epoch"]      for r in records]
losses     = [r["train_loss"] for r in records]
val_dices  = [r["val_dice"]   for r in records]

print(f"\n  Epochs in log    : {epochs_x[0]} -> {epochs_x[-1]}  ({len(records)} records)")
print(f"  Best val Dice in log : {max(val_dices):.4f}  (epoch {epochs_x[val_dices.index(max(val_dices))]})")
print(f"  New-best saves at    : {sorted(set(best_epochs))}")

# ── 3. Plot ───────────────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(12, 6))

color_loss = "#E05252"
color_dice = "#4A90D9"

ax1.set_xlabel("Epoch", fontsize=13)
ax1.set_ylabel("Train Loss", color=color_loss, fontsize=13)
ax1.plot(epochs_x, losses, color=color_loss, linewidth=1.8,
         label="Train Loss", zorder=2)
ax1.tick_params(axis="y", labelcolor=color_loss)
ax1.set_ylim(min(losses) * 0.97, max(losses) * 1.03)

ax2 = ax1.twinx()
ax2.set_ylabel("Val Dice", color=color_dice, fontsize=13)
ax2.plot(epochs_x, val_dices, color=color_dice, linewidth=1.8,
         label="Val Dice", zorder=2)
ax2.tick_params(axis="y", labelcolor=color_dice)
ax2.set_ylim(min(val_dices) * 0.97, max(val_dices) * 1.01)

# mark checkpoint epoch
ax1.axvline(epoch, color="#2CA02C", linewidth=1.5, linestyle="--", alpha=0.85, zorder=3)
ax2.scatter([epoch], [val_dice], color="#2CA02C", s=90, zorder=5)
ax2.annotate(
    f"best_model.pt\nEp {epoch}  Dice={val_dice:.4f}",
    xy=(epoch, val_dice),
    xytext=(epoch + 2, min(val_dices) + (max(val_dices) - min(val_dices)) * 0.15),
    fontsize=9,
    color="#2CA02C",
    arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=1.2),
)

# title + legend
fig.suptitle(
    f"BraTS3D Training Progression  |  {total_params:,} params  |  LR={lr:.2e}",
    fontsize=13, y=1.01,
)

loss_patch = mpatches.Patch(color=color_loss, label="Train Loss")
dice_patch = mpatches.Patch(color=color_dice, label="Val Dice")
best_line  = mpatches.Patch(color="#2CA02C", label=f"Saved best (Ep {epoch})")
fig.legend(handles=[loss_patch, dice_patch, best_line],
           loc="upper right", bbox_to_anchor=(0.97, 0.97), fontsize=10)

plt.tight_layout()
out = Path("runs/training_progression.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\n  Graph saved -> {out}")
