# Multimodal MRI Dataset

A PyTorch Dataset for four-channel brain MRI volumes stored as NIfTI. The channel order is T1, T1ce, T2, FLAIR. It returns an image tensor shaped (4,D,H,W) and an integer mask shaped (D,H,W).

## Install

    pip install torch numpy nibabel

## Example

    from medical_imaging.datasets import MultimodalMRIDataset, SubjectRecord
    from torch.utils.data import DataLoader

    subject = SubjectRecord(
        subject_id="case-001",
        modalities={
            "t1": "case-001_t1.nii.gz",
            "t1ce": "case-001_t1ce.nii.gz",
            "t2": "case-001_t2.nii.gz",
            "flair": "case-001_flair.nii.gz",
        },
        mask="case-001_seg.nii.gz",
    )
    dataset = MultimodalMRIDataset([subject], label_mapping={4: 3}, return_metadata=True)
    images, masks, metadata = next(iter(DataLoader(dataset, batch_size=1)))

All scans and masks must already be registered to a common grid. Shape, affine, and spacing are validated; misaligned scans are not silently resampled. No patient data is included.
