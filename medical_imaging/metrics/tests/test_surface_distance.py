import numpy as np
import pytest
pytest.importorskip("scipy")
from medical_imaging.metrics import hd95, assd, surface_distances

def test_identical_masks_have_zero_distance():
    mask = np.zeros((12, 12, 12), dtype=bool); mask[2:8, 3:9, 4:10] = True
    assert hd95(mask, mask) == 0.0
    assert assd(mask, mask) == 0.0

def test_shifted_masks_have_positive_distance():
    a = np.zeros((20, 20), dtype=bool); b = np.zeros_like(a)
    a[3:8, 3:8] = True; b[5:10, 3:8] = True
    assert hd95(a, b) > 0 and assd(a, b) > 0

def test_spacing_is_physical_and_empty_policy_is_explicit():
    a = np.zeros((10, 10), dtype=bool); b = np.zeros_like(a)
    a[2:4, 2:4] = True; b[3:5, 2:4] = True
    assert hd95(a, b, spacing=(2., 1.)) > hd95(a, b, spacing=(1., 1.))
    assert hd95(np.zeros_like(a), np.zeros_like(a)) == 0.0
    assert np.isinf(assd(a, np.zeros_like(a)))

def test_invalid_spacing_rejected():
    with pytest.raises(ValueError):
        surface_distances(np.ones((3, 3)), np.ones((3, 3)), spacing=(1., 0.))
