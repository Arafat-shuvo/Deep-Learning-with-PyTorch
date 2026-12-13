"""PyTorch Dataset for aligned four-modality brain MRI NIfTI volumes."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence
import numpy as np
import torch
from torch.utils.data import Dataset

MODALITY_ORDER = ("t1", "t1ce", "t2", "flair")

@dataclass(frozen=True)
class SubjectRecord:
    """Paths for one subject and its segmentation label."""
    modalities: Mapping[str, str | Path]
    mask: str | Path
    subject_id: str = ""

def load_nifti(path: str | Path, *, dtype=np.float32):
    """Return (array, voxel spacing, affine); requires optional nibabel."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("NIfTI loading requires nibabel: pip install nibabel") from exc
    image = nib.load(str(path))
    return (np.asarray(image.dataobj, dtype=dtype),
            tuple(float(v) for v in image.header.get_zooms()[:3]),
            np.asarray(image.affine, dtype=np.float64))

class MultimodalMRIDataset(Dataset):
    """Return image (4,D,H,W), integer mask (D,H,W), and optional metadata.

    All modalities and masks must be pre-registered to a common grid. The
    loader validates geometry and never silently resamples clinical images.
    """
    def __init__(self, subjects: Sequence[SubjectRecord], *,
                 label_mapping: Mapping[int, int] | None = None,
                 transform: Callable | None = None, return_metadata: bool = False,
                 loader: Callable = load_nifti):
        self.subjects = tuple(subjects)
        self.label_mapping = dict(label_mapping or {})
        self.transform = transform
        self.return_metadata = return_metadata
        self.loader = loader
        if not self.subjects:
            raise ValueError("subjects must contain at least one subject")
        for i, subject in enumerate(self.subjects):
            missing = set(MODALITY_ORDER) - set(subject.modalities)
            if missing:
                raise ValueError(f"Subject {i} missing modalities: {sorted(missing)}")

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, index):
        subject = self.subjects[index]
        volumes, ref_shape, ref_spacing, ref_affine = [], None, None, None
        for modality in MODALITY_ORDER:
            array, spacing, affine = self.loader(subject.modalities[modality])
            if array.ndim != 3:
                raise ValueError(f"{modality} must be 3D; got {array.shape}")
            if ref_shape is None:
                ref_shape, ref_spacing, ref_affine = array.shape, spacing, affine
            elif array.shape != ref_shape:
                raise ValueError(f"{modality} shape {array.shape} != {ref_shape}")
            elif not np.allclose(affine, ref_affine, atol=1e-4):
                raise ValueError(f"{modality} affine does not match reference")
            elif not np.allclose(spacing, ref_spacing, atol=1e-4):
                raise ValueError(f"{modality} spacing does not match reference")
            volumes.append(np.asarray(array, dtype=np.float32))
        mask, mask_spacing, mask_affine = self.loader(subject.mask, dtype=np.int16)
        if mask.ndim != 3 or mask.shape != ref_shape:
            raise ValueError(f"Mask shape {mask.shape} does not match MRI shape {ref_shape}")
        if not np.allclose(mask_affine, ref_affine, atol=1e-4):
            raise ValueError("Mask affine does not match MRI affine")
        if not np.allclose(mask_spacing, ref_spacing, atol=1e-4):
            raise ValueError("Mask spacing does not match MRI spacing")
        image = np.stack(volumes, axis=0)
        mask = np.asarray(mask, dtype=np.int64)
        if self.label_mapping:
            mapped = mask.copy()
            for source, target in self.label_mapping.items():
                mapped[mask == int(source)] = int(target)
            mask = mapped
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        image_tensor = torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32)
        mask_tensor = torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.long)
        if not self.return_metadata:
            return image_tensor, mask_tensor
        metadata = {"subject_id": subject.subject_id, "spacing": tuple(ref_spacing),
                    "affine": np.array(ref_affine, copy=True),
                    "original_shape": tuple(ref_shape), "modality_order": MODALITY_ORDER}
        return image_tensor, mask_tensor, metadata
