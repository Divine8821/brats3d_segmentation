"""
losses.py
Multi-head binary losses for 3D U-Net brain tumour segmentation.

  BinaryDiceFocalLoss : Dice + Focal per binary head
  MultiHeadLoss       : combines all three heads + deep supervision

Label space (after remap in dataset.py):
  0 = Background
  1 = NCR / Non-Enhancing Tumour
  2 = Peritumoral Oedema
  3 = Enhancing Tumour  (remapped from 4)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ════════════════════════════════════════════════════════════════════
# BINARY DICE + FOCAL  (per head)
# ════════════════════════════════════════════════════════════════════

class BinaryDiceFocalLoss(nn.Module):
    """
    Combined loss for one binary segmentation head.
      Dice  — handles class imbalance volumetrically
      Focal — focuses on hard misclassified voxels

    pos_weight : upweights positive class in Focal
    gamma      : focal modulating factor
    """

    def __init__(self,
                 pos_weight: float = 1.0,
                 gamma:      float = 2.0,
                 smooth:     float = 1e-6):
        super().__init__()
        self.gamma      = gamma
        self.pos_weight = pos_weight
        self.smooth     = smooth

    def dice_loss(self, pred:       torch.Tensor,
                        target_bin: torch.Tensor) -> torch.Tensor:
        """
        pred       : (B, 2, ...) logits
        target_bin : (B, 1, ...) binary 0/1
        """
        prob  = torch.softmax(pred, dim=1)[:, 1:2]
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
                target_bin: torch.Tensor) -> torch.Tensor:
        """
        pred       : (B, 2, D, H, W) logits
        target_bin : (B, 1, D, H, W) binary GT
        """
        return self.dice_loss(pred, target_bin) + self.focal_loss(pred, target_bin)


# ════════════════════════════════════════════════════════════════════
# MULTI-HEAD LOSS  (deep supervision integrated)
# ════════════════════════════════════════════════════════════════════

class MultiHeadLoss(nn.Module):
    """
    Combined loss for three binary heads + optional deep supervision.

    Handles two forward signatures:
      Training (6 outputs) : out_ed, out_ncr, out_et,
                              aux_ed, aux_ncr, aux_et
      Inference (3 outputs) : out_ed, out_ncr, out_et

    Per-head pos_weight:
      ED  — 2.0
      NCR — 2.0
      ET  — 6.0  (rarest class, highest weight)

    ET is weighted 2x in the total loss.
    aux_weight: deep supervision contribution (0.4, follows nnU-Net).
    """

    def __init__(self, aux_weight: float = 0.4):
        super().__init__()
        self.aux_weight = aux_weight

        self.loss_ed  = BinaryDiceFocalLoss(pos_weight=2.0)
        self.loss_ncr = BinaryDiceFocalLoss(pos_weight=2.0)
        self.loss_et  = BinaryDiceFocalLoss(pos_weight=6.0)

    def _extract_targets(self, label: torch.Tensor) -> tuple:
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
                        label:   torch.Tensor) -> tuple:
        ed_bin, ncr_bin, et_bin = self._extract_targets(label)

        l_ed  = self.loss_ed (out_ed,  ed_bin)
        l_ncr = self.loss_ncr(out_ncr, ncr_bin)
        l_et  = self.loss_et (out_et,  et_bin)

        total = l_ed + l_ncr + 2.0 * l_et   # ET weighted 2x
        return total, l_ed, l_ncr, l_et

    def forward(self,
                outputs: tuple,
                label:   torch.Tensor) -> tuple:
        """
        outputs : tuple of 3 (inference) or 6 (training) tensors
        label   : (B, 1, D, H, W) with values 0,1,2,3

        Returns : (total_loss, l_ed, l_ncr, l_et)
        """
        if len(outputs) == 6:
            out_ed, out_ncr, out_et, aux_ed, aux_ncr, aux_et = outputs

            main_total, l_ed, l_ncr, l_et = self._compute_losses(
                out_ed, out_ncr, out_et, label)
            aux_total, _, _, _ = self._compute_losses(
                aux_ed, aux_ncr, aux_et, label)

            total = main_total + self.aux_weight * aux_total
            return total, l_ed, l_ncr, l_et

        elif len(outputs) == 3:
            out_ed, out_ncr, out_et = outputs
            return self._compute_losses(out_ed, out_ncr, out_et, label)

        else:
            raise ValueError(
                f"MultiHeadLoss expects 3 or 6 outputs, got {len(outputs)}"
            )
