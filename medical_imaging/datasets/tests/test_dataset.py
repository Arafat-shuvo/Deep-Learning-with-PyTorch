import numpy as np
import pytest
torch = pytest.importorskip("torch")
from medical_imaging.datasets import MultimodalMRIDataset, SubjectRecord

def fake_loader_factory():
    arrays = {k: np.full((4, 5, 6), i, dtype=np.float32)
              for i, k in enumerate(("t1", "t1ce", "t2", "flair"), 1)}
    arrays["mask"] = np.zeros((4, 5, 6), dtype=np.int16)
    arrays["mask"][0, 0, 1] = 4
    def loader(path, dtype=np.float32):
        return arrays[str(path)].astype(dtype), (1., 1., 1.), np.eye(4)
    return loader

def test_channel_order_label_mapping_and_metadata():
    record = SubjectRecord({k: k for k in ("t1", "t1ce", "t2", "flair")}, "mask", "demo")
    image, mask, meta = MultimodalMRIDataset([record], label_mapping={4: 3},
        return_metadata=True, loader=fake_loader_factory())[0]
    assert image.shape == (4, 4, 5, 6)
    assert image[:, 0, 0, 0].tolist() == [1., 2., 3., 4.]
    assert mask.dtype == torch.long and int(mask[0, 0, 1]) == 3
    assert meta["subject_id"] == "demo"

def test_missing_modality_rejected():
    with pytest.raises(ValueError, match="missing modalities"):
        MultimodalMRIDataset([SubjectRecord({"t1": "t1"}, "mask")], loader=fake_loader_factory())

def test_misaligned_shape_rejected():
    base = fake_loader_factory()
    def loader(path, dtype=np.float32):
        arr, spacing, affine = base(path, dtype)
        if str(path) == "t2": arr = np.zeros((2, 2, 2), dtype=dtype)
        return arr, spacing, affine
    record = SubjectRecord({k: k for k in ("t1", "t1ce", "t2", "flair")}, "mask")
    with pytest.raises(ValueError, match="does not match"):
        MultimodalMRIDataset([record], loader=loader)[0]
