import numpy as np
import torch
from scipy.ndimage import (
    binary_erosion, binary_dilation, distance_transform_edt
)


def morphological_maps(label_np: np.ndarray) -> torch.Tensor:
    """
    Compute 4-channel morphological guidance from a label volume.
    Input:  label_np — numpy array (D, H, W), any dtype
    Output: torch tensor (4, D, H, W) float32
        ch0: normalised distance transform
        ch1: eroded mask  (structural core)
        ch2: dilated mask (boundary zone)
        ch3: boundary     (dilation XOR erosion)
    """
    struct  = np.ones((3, 3, 3), dtype=bool)
    mask    = (label_np > 0).astype(bool)

    # gracefully handle all-background slices (empty label)
    if mask.sum() == 0:
        empty = np.zeros((4,) + label_np.shape, dtype=np.float32)
        return torch.from_numpy(empty)

    eroded   = binary_erosion(mask,  structure=struct, iterations=2)
    dilated  = binary_dilation(mask, structure=struct, iterations=2)
    dist     = distance_transform_edt(mask).astype(np.float32)
    dist    /= (dist.max() + 1e-8)
    boundary = (dilated ^ eroded).astype(np.float32)

    out = np.stack([
        dist,
        eroded.astype(np.float32),
        dilated.astype(np.float32),
        boundary,
    ], axis=0)                                   # (4, D, H, W)
    return torch.from_numpy(out)


class MorphAttentionGate(torch.nn.Module):
    """Gate skip-connection features using morphological priors."""

    def __init__(self, feat_ch: int, morph_ch: int = 4):
        super().__init__()
        self.gate = torch.nn.Sequential(
            torch.nn.Conv3d(feat_ch + morph_ch, feat_ch, kernel_size=1),
            torch.nn.BatchNorm3d(feat_ch),
            torch.nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor,
                morph: torch.Tensor) -> torch.Tensor:
        m = torch.nn.functional.interpolate(
            morph, size=skip.shape[2:],
            mode="trilinear", align_corners=False
        )
        w = self.gate(torch.cat([skip, m], dim=1))
        return skip * w