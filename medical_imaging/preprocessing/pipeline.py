"""Composable intensity preprocessing for MRI volumes."""
import numpy as np
from .normalization import zscore_nonzero, minmax_normalize

class MRIPreprocessingPipeline:
    """Normalize each MRI channel independently; keep integer labels discrete."""
    def __init__(self, normalization="zscore", preserve_background=True):
        if normalization not in ("zscore", "minmax", "none"):
            raise ValueError("normalization must be zscore, minmax, or none")
        self.normalization, self.preserve_background = normalization, preserve_background

    def __call__(self, image, mask):
        image, mask = np.asarray(image), np.asarray(mask)
        if image.ndim != 4 or mask.ndim != 3 or image.shape[1:] != mask.shape:
            raise ValueError("expected image (C,D,H,W) and mask (D,H,W) with matching spatial shape")
        if not np.issubdtype(mask.dtype, np.integer):
            raise TypeError("segmentation mask must contain integer class IDs")
        if self.normalization == "none": normalized = image.astype(np.float32, copy=True)
        else:
            fn = zscore_nonzero if self.normalization == "zscore" else minmax_normalize
            normalized = np.stack([fn(ch, preserve_background=self.preserve_background) for ch in image]).astype(np.float32)
        return normalized, mask.astype(np.int64, copy=True)
