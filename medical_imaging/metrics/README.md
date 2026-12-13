# HD95 and Average Symmetric Surface Distance

This module provides two boundary metrics for binary 2D/3D masks. Unlike Dice, these quantify distances between object surfaces. Distances are returned in the physical units implied by voxel spacing (for example, millimetres).

- **HD95**: the 95th percentile of the concatenated directed surface-to-surface distances. It is a robust alternative to the maximum Hausdorff distance.
- **ASSD**: the arithmetic mean of the same symmetric distance samples.

## Example

    import numpy as np
    from medical_imaging.metrics import hd95, assd, per_class_metrics
    prediction = np.zeros((32, 64, 64), dtype=np.uint8)
    target = np.zeros_like(prediction)
    prediction[8:20, 20:35, 20:35] = 1
    target[9:21, 20:35, 20:35] = 1
    print(hd95(prediction, target, spacing=(2.5, 1.0, 1.0)))
    print(assd(prediction, target, spacing=(2.5, 1.0, 1.0)))

Install the optional dependency with `pip install scipy`. Both-empty masks return 0.0; if exactly one mask is empty, the result is positive infinity. This explicit policy avoids silently treating a missing segmentation as a perfect result. `per_class_metrics` expects integer class maps and excludes background class 0 by default.
