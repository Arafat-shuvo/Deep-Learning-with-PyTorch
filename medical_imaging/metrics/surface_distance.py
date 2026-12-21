"""Spacing-aware HD95 and ASSD metrics for binary 2D/3D masks."""
from __future__ import annotations
import numpy as np

def _surface(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage
    except ImportError as exc:
        raise ImportError("Surface distance metrics require scipy: pip install scipy") from exc
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
    return mask & ~eroded

def _validate(prediction, target, spacing):
    pred, true = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if pred.ndim not in (2, 3) or true.ndim != pred.ndim:
        raise ValueError("prediction and target must be 2D or 3D masks of equal rank")
    if pred.shape != true.shape:
        raise ValueError(f"mask shapes differ: {pred.shape} vs {true.shape}")
    if spacing is None:
        spacing = (1.0,) * pred.ndim
    spacing = tuple(float(v) for v in spacing)
    if len(spacing) != pred.ndim or any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError("spacing must contain one positive finite value per spatial axis")
    return pred, true, spacing

def surface_distances(prediction, target, spacing=None) -> np.ndarray:
    """Return concatenated symmetric surface distances in physical units.

    Both empty masks return an empty array; exactly one empty mask returns
    [inf]. Callers can then apply a consistent metric policy.
    """
    from scipy import ndimage
    pred, true, spacing = _validate(prediction, target, spacing)
    if not pred.any() and not true.any():
        return np.array([], dtype=np.float64)
    if not pred.any() or not true.any():
        return np.array([np.inf], dtype=np.float64)
    pred_surface, true_surface = _surface(pred), _surface(true)
    distance_to_true = ndimage.distance_transform_edt(~true_surface, sampling=spacing)
    distance_to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    return np.concatenate((distance_to_true[pred_surface], distance_to_pred[true_surface]))

def _empty_policy(distances: np.ndarray) -> float | None:
    if distances.size == 0:
        return 0.0
    if np.isinf(distances).any():
        return float("inf")
    return None

def hd95(prediction, target, spacing=None, percentile: float = 95.0) -> float:
    """Symmetric percentile Hausdorff distance (default 95th percentile)."""
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    distances = surface_distances(prediction, target, spacing)
    policy = _empty_policy(distances)
    return policy if policy is not None else float(np.percentile(distances, percentile))

def assd(prediction, target, spacing=None) -> float:
    """Average symmetric surface distance in physical units."""
    distances = surface_distances(prediction, target, spacing)
    policy = _empty_policy(distances)
    return policy if policy is not None else float(distances.mean())

def per_class_metrics(prediction, target, num_classes: int, spacing=None,
                      include_background: bool = False) -> dict[int, dict[str, float]]:
    """Compute HD95 and ASSD independently for each integer class ID."""
    pred, true = np.asarray(prediction), np.asarray(target)
    if pred.shape != true.shape:
        raise ValueError("prediction and target shapes must match")
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    first_class = 0 if include_background else 1
    return {class_id: {"hd95": hd95(pred == class_id, true == class_id, spacing),
                       "assd": assd(pred == class_id, true == class_id, spacing)}
            for class_id in range(first_class, num_classes)}
