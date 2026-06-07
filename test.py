import nibabel as nib
import numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt, binary_erosion, binary_dilation

case_dir  = Path(r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\data\combined\BraTS2021_00834")
case_name = "BraTS2021_00834"

seg_path = case_dir / f"{case_name}_seg.nii.gz"
seg = nib.load(str(seg_path)).get_fdata(dtype=np.float32).astype(np.uint8)
seg[seg == 4] = 3

print(f"Seg shape  : {seg.shape}")
print(f"Unique labels: {np.unique(seg).tolist()}")
print(f"Tumour voxels: {int((seg > 0).sum()):,}")

# test each computation step
mask   = (seg > 0).astype(bool)
struct = np.ones((3,3,3), dtype=bool)

print("\nTesting distance_transform_edt...")
dist = distance_transform_edt(mask).astype(np.float32)
print(f"  dist max: {dist.max():.2f}")

print("Testing binary_erosion...")
eroded = binary_erosion(mask, structure=struct, iterations=2).astype(np.float32)
print(f"  eroded sum: {eroded.sum():,}")

print("Testing binary_dilation...")
dilated = binary_dilation(mask, structure=struct, iterations=2).astype(np.float32)
print(f"  dilated sum: {dilated.sum():,}")

print("Testing boundary...")
boundary = (dilated.astype(bool) ^ eroded.astype(bool)).astype(np.float32)
print(f"  boundary sum: {boundary.sum():,}")

print("\nAll steps passed — morph map computable")