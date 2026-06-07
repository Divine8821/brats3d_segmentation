"""
model.py
3D U-Net with:
  - Morphological Attention Gates on skip connections
  - Three binary output heads (ED, NCR, ET)
  - Deep Supervision auxiliary heads at dec2 level (training only)
  - Squeeze-and-Excitation channel attention on encoder blocks
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from morphology import MorphAttentionGate


# ════════════════════════════════════════════════════════════════════
# BUILDING BLOCKS
# ════════════════════════════════════════════════════════════════════

def double_conv(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1, bias=False),
        nn.BatchNorm3d(co),
        nn.ReLU(inplace=True),
        nn.Conv3d(co, co, 3, padding=1, bias=False),
        nn.BatchNorm3d(co),
        nn.ReLU(inplace=True),
    )


class SEBlock3D(nn.Module):
    """
    Squeeze-and-Excitation channel attention for 3D feature maps.
    Learns which feature channels are most informative per region.
    Adds ~0.1% parameters — negligible overhead.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc   = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1, 1)
        return x * w


class EncoderBlock(nn.Module):
    """Double conv + SE channel attention."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = double_conv(in_ch, out_ch)
        self.se   = SEBlock3D(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.conv(x))


def _pad_to(d: torch.Tensor,
            target: torch.Tensor) -> torch.Tensor:
    """Pad d to match target spatial dims if needed."""
    if d.shape[2:] == target.shape[2:]:
        return d
    pad_d = tuple(target.shape[i] - d.shape[i] for i in range(2, 5))
    pad   = (0, pad_d[2], 0, pad_d[1], 0, pad_d[0])
    return F.pad(d, pad)


# ════════════════════════════════════════════════════════════════════
# MAIN MODEL
# ════════════════════════════════════════════════════════════════════

class UNet3D(nn.Module):
    """
    3D U-Net with:
      - SE encoder blocks
      - Morphological attention gates on all skip connections
      - Three binary output heads: ED / NCR / ET
      - Deep supervision auxiliary heads at dec2 (training only)

    Forward returns:
      Training : (out_ed, out_ncr, out_et, aux_ed, aux_ncr, aux_et)
      Inference: (out_ed, out_ncr, out_et)
    Each tensor shape: (B, 2, D, H, W) — binary logits
    """

    def __init__(self, in_ch: int = 4,
                 base:  int = 32):
        super().__init__()
        f = [base * (2 ** i) for i in range(4)]   # e.g. [32,64,128,256]

        # ── encoder (SE blocks) ───────────────────────────────────────
        self.enc1 = EncoderBlock(in_ch, f[0])
        self.enc2 = EncoderBlock(f[0],  f[1])
        self.enc3 = EncoderBlock(f[1],  f[2])
        self.pool = nn.MaxPool3d(2)

        # ── bottleneck ────────────────────────────────────────────────
        self.bottleneck = double_conv(f[2], f[3])

        # ── morphological attention gates ─────────────────────────────
        self.mag1 = MorphAttentionGate(f[0])
        self.mag2 = MorphAttentionGate(f[1])
        self.mag3 = MorphAttentionGate(f[2])

        # ── decoder ───────────────────────────────────────────────────
        self.up3  = nn.ConvTranspose3d(f[3], f[2], 2, stride=2)
        self.dec3 = double_conv(f[3], f[2])

        self.up2  = nn.ConvTranspose3d(f[2], f[1], 2, stride=2)
        self.dec2 = double_conv(f[2], f[1])

        self.up1  = nn.ConvTranspose3d(f[1], f[0], 2, stride=2)
        self.dec1 = double_conv(f[1], f[0])

        # ── main output heads (3 binary) ──────────────────────────────
        self.out_ed  = nn.Conv3d(f[0], 2, 1)   # Edema
        self.out_ncr = nn.Conv3d(f[0], 2, 1)   # NCR
        self.out_et  = nn.Conv3d(f[0], 2, 1)   # Enhancing Tumor

        # ── deep supervision auxiliary heads at dec2 ──────────────────
        # active only during training — gated by self.training
        self.aux_ed  = nn.Conv3d(f[1], 2, 1)
        self.aux_ncr = nn.Conv3d(f[1], 2, 1)
        self.aux_et  = nn.Conv3d(f[1], 2, 1)

    # ─────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor,
                morph: torch.Tensor):
        """
        x     : (B, 4, D, H, W)
        morph : (B, 4, D, H, W)

        Returns tuple of (B, 2, D, H, W) logit tensors:
          Training : (out_ed, out_ncr, out_et, aux_ed, aux_ncr, aux_et)
          Eval     : (out_ed, out_ncr, out_et)
        """
        # ── encode ───────────────────────────────────────────────────
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        bn = self.bottleneck(self.pool(s3))

        # ── morphological attention on skip connections ────────────────
        s1 = self.mag1(s1, morph)
        s2 = self.mag2(s2, morph)
        s3 = self.mag3(s3, morph)

        # ── decode ────────────────────────────────────────────────────
        d3 = self.dec3(torch.cat([_pad_to(self.up3(bn), s3), s3], dim=1))
        d2 = self.dec2(torch.cat([_pad_to(self.up2(d3), s2), s2], dim=1))
        d1 = self.dec1(torch.cat([_pad_to(self.up1(d2), s1), s1], dim=1))

        # ── main output heads ─────────────────────────────────────────
        out_ed  = self.out_ed(d1)
        out_ncr = self.out_ncr(d1)
        out_et  = self.out_et(d1)

        # ── deep supervision (training only) ──────────────────────────
        if self.training:
            # upsample aux outputs to match input spatial size
            aux_ed  = F.interpolate(self.aux_ed(d2),
                        size=x.shape[2:],
                        mode="trilinear", align_corners=False)
            aux_ncr = F.interpolate(self.aux_ncr(d2),
                        size=x.shape[2:],
                        mode="trilinear", align_corners=False)
            aux_et  = F.interpolate(self.aux_et(d2),
                        size=x.shape[2:],
                        mode="trilinear", align_corners=False)
            return out_ed, out_ncr, out_et, aux_ed, aux_ncr, aux_et

        return out_ed, out_ncr, out_et