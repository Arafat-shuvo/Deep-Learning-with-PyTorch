"""Intensity normalization for 3D MRI arrays."""
import numpy as np

def zscore_nonzero(volume, *, eps=1e-8, preserve_background=True):
    """Z-score non-zero voxels; optionally keep zero background exactly zero."""
    array = np.asarray(volume, dtype=np.float32)
    if eps <= 0: raise ValueError("eps must be positive")
    mask = array != 0 if preserve_background else np.ones(array.shape, dtype=bool)
    result = np.zeros_like(array, dtype=np.float32)
    values = array[mask]
    if values.size == 0: return result
    mean, std = float(values.mean()), float(values.std())
    if std < eps: result[mask] = 0.0
    else: result[mask] = (values - mean) / std
    return result

def minmax_normalize(volume, *, eps=1e-8, preserve_background=True):
    """Scale selected voxels to [0,1], safely handling constant volumes."""
    array = np.asarray(volume, dtype=np.float32)
    mask = array != 0 if preserve_background else np.ones(array.shape, dtype=bool)
    result = np.zeros_like(array, dtype=np.float32)
    values = array[mask]
    if values.size == 0: return result
    low, high = float(values.min()), float(values.max())
    if high - low < eps: result[mask] = 0.0
    else: result[mask] = (values - low) / (high - low)
    return result
