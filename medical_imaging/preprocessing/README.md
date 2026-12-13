# 3D MRI Preprocessing

Utilities for modality-wise intensity normalization and geometry-aware paired spatial operations.

## Intensity pipeline

    import numpy as np
    from medical_imaging.preprocessing import MRIPreprocessingPipeline
    image = np.random.rand(4, 32, 64, 64).astype("float32")
    mask = np.zeros((32, 64, 64), dtype="int16")
    image, mask = MRIPreprocessingPipeline("zscore")(image, mask)

Z-score normalization is applied independently to each modality over non-zero voxels by default; zero background remains zero. Constant-valued foreground regions are mapped to zero to avoid NaN/Inf. Min-max normalization is also available.

## Paired spatial operations

flip_volume_pair applies the same spatial flip to image and mask. resample_volume_pair uses linear interpolation for image intensities and nearest-neighbour interpolation for labels; install SciPy with pip install scipy. It returns the requested target spacing. If using NIfTI affine metadata, update the affine consistently with resampling in your application; this helper intentionally does not alter a NIfTI header.

No registration is performed. Ensure all modalities and masks share a common physical coordinate system before applying these transforms.
