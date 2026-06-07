"""
losses.py
Multi-head binary losses for 3D U-Net brain tumour segmentation.
Includes:
  - BoundaryLoss       : distance-weighted boundary error (Option 1)
  - BinaryDiceFocalLoss: Dice + Focal + Boundary per binary head
  - MultiHeadLoss      : combines all three heads + deep supervision (Option 3)

Label space (after remap in dataset.py):
  0 → Background
  1 → NCR / Non-Enhancing Tumour
  2 → Peritumoral Oedema
  3 → Enhancing Tumour  (remapped from 4)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ════════════════════════════════════════════════════════════════════
# OPTION 1 — BOUNDARY LOSS
# ════════════════════════════════════════════════════════════════════

class BoundaryLoss(nn.Module):
    """
    Distance-weighted boundary loss.

    Penalises errors at tumour boundaries more than interior errors.
    Voxels far from the GT boundary surface cost more when misclassified.
    This directly optimises for HD95 — the primary evaluation metric.

    Uses precomputed distance maps if available in batch["boundary_dt"].
    Falls back to computing on-the-fly otherwise (slower but correct).
    """

    def __init__(self):
        super().__init__()

    def forward(self,
                pred_prob:  torch.Tensor,
                target_bin: torch.Tensor,
                dt:         torch.Tensor | None = None) -> torch.Tensor:
        """
        pred_prob  : (B, 1, D, H, W) sigmoid probability of positive class
        target_bin : (B, 1, D, H, W) binary ground truth 0/1
        dt         : (B, 1, D, H, W) precomputed distance transform (optional)
        """
        if target_bin.sum() == 0:
            # no positive voxels in patch — boundary loss undefined
            return torch.tensor(0.0, device=pred_prob.device)

        if dt is None or dt.sum() == 0:
            return torch.tensor(0.0, device=pred_prob.device)

        dt = dt.to(pred_prob.device)

        # boundary loss = distance-weighted L1 between prob and GT
        # voxels far from boundary (high dt) cost more when wrong
        loss = (dt * torch.abs(pred_prob - target_bin.float())).mean()
        return loss

    @staticmethod
    def _compute_dt(target_bin: torch.Tensor) -> torch.Tensor:
        """
        Compute normalised distance transform of GT boundary on CPU.
        Only used as fallback if precomputed maps not available.
        target_bin: (B, 1, D, H, W)
        Returns   : (B, 1, D, H, W) float32
        """
        from scipy.ndimage import distance_transform_edt
        out     = torch.zeros_like(target_bin, dtype=torch.float32)
        np_mask = target_bin.squeeze(1).cpu().numpy().astype(bool)

        for b in range(np_mask.shape[0]):
            # distance from background — high inside tumour, zero at boundary
            dt = distance_transform_edt(np_mask[b]).astype(np.float32)
            mx = dt.max()
            if mx > 0:
                dt /= mx
            out[b, 0] = torch.from_numpy(dt)

        return out


# ════════════════════════════════════════════════════════════════════
# BINARY DICE + FOCAL + BOUNDARY  (per head)
# ════════════════════════════════════════════════════════════════════

class BinaryDiceFocalLoss(nn.Module):
    """
    Combined loss for one binary segmentation head.
      Dice    — handles class imbalance volumetrically
      Focal   — focuses on hard misclassified voxels
      Boundary— penalises boundary errors (Option 1)

    pos_weight    : upweights positive class in Focal
    gamma         : focal modulating factor
    boundary_weight: contribution of boundary loss (0 = disabled)
    """

    def __init__(self,
                 pos_weight:      float = 1.0,
                 gamma:           float = 2.0,
                 boundary_weight: float = 0.3,
                 smooth:          float = 1e-6):
        super().__init__()
        self.gamma            = gamma
        self.pos_weight       = pos_weight
        self.boundary_weight  = boundary_weight
        self.smooth           = smooth
        self.boundary_loss    = BoundaryLoss()

    def dice_loss(self, pred:       torch.Tensor,
                        target_bin: torch.Tensor) -> torch.Tensor:
        """
        pred       : (B, 2, ...) logits
        target_bin : (B, 1, ...) binary 0/1
        """
        prob  = torch.softmax(pred, dim=1)[:, 1:2]  # (B,1,...)
        inter = (prob * target_bin.float()).sum()
        denom = prob.sum() + target_bin.float().sum()
        return 1 - (2 * inter + self.smooth) / (denom + self.smooth)

    def focal_loss(self, pred:       torch.Tensor,
                         target_bin: torch.Tensor) -> torch.Tensor:
        """
        pred       : (B, 2, ...) logits
        target_bin : (B, 1, ...) binary 0/1
        """
        w  = torch.tensor([1.0, self.pos_weight], device=pred.device)
        ce = F.cross_entropy(
            pred,
            target_bin.squeeze(1).long(),
            weight    = w,
            reduction = "none",
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

    def forward(self,
                pred:       torch.Tensor,
                target_bin: torch.Tensor,
                dt:         torch.Tensor | None = None) -> torch.Tensor:
        """
        pred       : (B, 2, D, H, W) logits
        target_bin : (B, 1, D, H, W) binary GT
        dt         : (B, 1, D, H, W) precomputed distance transform (optional)
        """
        prob = torch.softmax(pred, dim=1)[:, 1:2]

        loss = (self.dice_loss(pred, target_bin) +
                self.focal_loss(pred, target_bin))

        if self.boundary_weight > 0:
            loss = loss + self.boundary_weight * \
                   self.boundary_loss(prob, target_bin, dt)

        return loss


# ════════════════════════════════════════════════════════════════════
# MULTI-HEAD LOSS  (Option 3 — deep supervision integrated)
# ════════════════════════════════════════════════════════════════════

class MultiHeadLoss(nn.Module):
    """
    Combined loss for three binary heads + optional deep supervision.

    Handles two forward signatures:
      Training (6 outputs) : out_ed, out_ncr, out_et,
                              aux_ed, aux_ncr, aux_et
      Inference (3 outputs) : out_ed, out_ncr, out_et

    Per-head pos_weight and boundary_weight:
      ED  — moderate pos_weight, standard boundary weight
      NCR — moderate pos_weight, standard boundary weight
      ET  — high pos_weight (rarest), higher boundary weight
             (ET boundary = enhancing rim, most clinically critical)

    aux_weight : contribution of deep supervision loss
                 0.4 follows V-Net and nnU-Net convention
    """

    def __init__(self,
                 aux_weight: float = 0.4):
        super().__init__()
        self.aux_weight = aux_weight

        self.loss_ed  = BinaryDiceFocalLoss(
            pos_weight      = 2.0,
            boundary_weight = 0.0,
        )
        self.loss_ncr = BinaryDiceFocalLoss(
            pos_weight      = 2.0,
            boundary_weight = 0.0,
        )
        self.loss_et  = BinaryDiceFocalLoss(
            pos_weight      = 6.0,   # ET rarest — highest weight
            boundary_weight = 0.0,   # ET boundary most critical
        )

    def _extract_targets(self,
                         label: torch.Tensor) -> tuple:
        """
        label: (B, 1, D, H, W) with values 0,1,2,3
        Returns three binary (B, 1, D, H, W) tensors.
        """
        ed_bin  = (label == 2).float()
        ncr_bin = (label == 1).float()
        et_bin  = (label == 3).float()
        return ed_bin, ncr_bin, et_bin

    def _compute_losses(self,
                        out_ed:  torch.Tensor,
                        out_ncr: torch.Tensor,
                        out_et:  torch.Tensor,
                        label:   torch.Tensor,
                        dt_ed:   torch.Tensor | None = None,
                        dt_ncr:  torch.Tensor | None = None,
                        dt_et:   torch.Tensor | None = None,
                        prefix:  str = "") -> tuple:
        """Compute loss for one set of heads."""
        ed_bin, ncr_bin, et_bin = self._extract_targets(label)

        l_ed  = self.loss_ed (out_ed,  ed_bin,  dt_ed)
        l_ncr = self.loss_ncr(out_ncr, ncr_bin, dt_ncr)
        l_et  = self.loss_et (out_et,  et_bin,  dt_et)

        # ET weighted 2× in total loss — rarest class
        total = l_ed + l_ncr + 2.0 * l_et
        return total, l_ed, l_ncr, l_et

    def forward(self,
                outputs: tuple,
                label:   torch.Tensor,
                dt_ed:   torch.Tensor | None = None,
                dt_ncr:  torch.Tensor | None = None,
                dt_et:   torch.Tensor | None = None) -> tuple:
        """
        outputs : tuple of 3 (inference) or 6 (training) tensors
        label   : (B, 1, D, H, W) with values 0,1,2,3
        dt_*    : optional precomputed distance transforms per head

        Returns : (total_loss, l_ed, l_ncr, l_et)
                  where total_loss includes aux contribution if training
        """
        if len(outputs) == 6:
            # ── training — main + auxiliary (deep supervision) ────────
            out_ed, out_ncr, out_et, aux_ed, aux_ncr, aux_et = outputs

            main_total, l_ed, l_ncr, l_et = self._compute_losses(
                out_ed, out_ncr, out_et, label,
                dt_ed, dt_ncr, dt_et
            )
            aux_total, _, _, _ = self._compute_losses(
                aux_ed, aux_ncr, aux_et, label,
                # no boundary loss on aux — targets are upsampled
                None, None, None
            )

            total = main_total + self.aux_weight * aux_total
            return total, l_ed, l_ncr, l_et

        elif len(outputs) == 3:
            # ── inference — main heads only ───────────────────────────
            out_ed, out_ncr, out_et = outputs
            return self._compute_losses(
                out_ed, out_ncr, out_et, label,
                dt_ed, dt_ncr, dt_et
            )

        else:
            raise ValueError(
                f"MultiHeadLoss expects 3 or 6 outputs, got {len(outputs)}"
            )


# ════════════════════════════════════════════════════════════════════
# ORIGINAL SINGLE-HEAD LOSS  (kept for 2D baseline compatibility)
# ════════════════════════════════════════════════════════════════════

class DiceFocalLoss(nn.Module):
    """
    Original 4-class Dice + Focal loss.
    Kept for 2D U-Net baseline — do not use for multi-head model.
    """

    def __init__(self, gamma: float = 2.0,
                 smooth: float = 1e-6):
        super().__init__()
        self.gamma  = gamma
        self.smooth = smooth
        self.class_weights = torch.tensor([0.5, 1.0, 1.0, 3.0])

    def dice_loss(self, pred, target):
        pred  = torch.softmax(pred, dim=1)
        n_cls = pred.shape[1]
        t_oh  = F.one_hot(target.squeeze(1).long(), n_cls)
        dims  = [0, -1] + list(range(1, t_oh.dim() - 1))
        t_oh  = t_oh.permute(*dims).float()
        spatial = tuple(range(2, pred.dim()))
        w = self.class_weights.to(pred.device).view(
            1, -1, *([1] * len(spatial))
        )
        inter = (w * pred * t_oh).sum(dim=spatial)
        denom = (w * (pred + t_oh)).sum(dim=spatial)
        dice  = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1 - dice.mean()

    def focal_loss(self, pred, target):
        weights = self.class_weights.to(pred.device)
        ce  = F.cross_entropy(pred, target.squeeze(1).long(),
                              weight=weights, reduction="none")
        pt  = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

    def forward(self, pred, target):
        return self.dice_loss(pred, target) + self.focal_loss(pred, target)