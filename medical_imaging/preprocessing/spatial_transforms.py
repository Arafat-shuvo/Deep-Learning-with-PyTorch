"""Spatial transforms that keep MRI images and discrete masks aligned."""
import numpy as np

def flip_volume_pair(image, mask, axis):
    """Flip image (C,D,H,W) and mask (D,H,W) along the same spatial axis."""
    image, mask = np.asarray(image), np.asarray(mask)
    if image.ndim != 4 or mask.ndim != 3 or image.shape[1:] != mask.shape:
        raise ValueError("expected image (C,D,H,W) and mask (D,H,W) with matching space")
    if axis not in (0, 1, 2): raise ValueError("axis must be 0, 1, or 2")
    return np.flip(image, axis=axis + 1).copy(), np.flip(mask, axis=axis).copy()

def resample_volume_pair(image, mask, spacing, target_spacing):
    """Resample images linearly and masks with nearest-neighbour interpolation."""
    from scipy import ndimage
    image, mask = np.asarray(image), np.asarray(mask)
    spacing, target_spacing = tuple(map(float, spacing)), tuple(map(float, target_spacing))
    if image.ndim != 4 or mask.ndim != 3 or image.shape[1:] != mask.shape:
        raise ValueError("expected image (C,D,H,W) and mask (D,H,W) with matching space")
    if len(spacing) != 3 or len(target_spacing) != 3 or any(v <= 0 for v in spacing + target_spacing):
        raise ValueError("spacing and target_spacing must contain three positive values")
    zoom = tuple(s / t for s, t in zip(spacing, target_spacing))
    out_image = np.stack([ndimage.zoom(ch, zoom, order=1) for ch in image]).astype(np.float32)
    out_mask = ndimage.zoom(mask, zoom, order=0).astype(mask.dtype, copy=False)
    return out_image, out_mask, target_spacing
