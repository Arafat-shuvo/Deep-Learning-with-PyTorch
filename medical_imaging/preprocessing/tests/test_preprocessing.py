import numpy as np
import pytest
from medical_imaging.preprocessing import zscore_nonzero, MRIPreprocessingPipeline, flip_volume_pair

def test_zscore_preserves_zero_background():
    x = np.array([0, 1, 2, 3], dtype=np.float32).reshape(1, 2, 2)
    y = zscore_nonzero(x)
    assert y[0, 0, 0] == 0
    assert abs(float(y[x != 0].mean())) < 1e-6
    assert abs(float(y[x != 0].std()) - 1) < 1e-6

def test_constant_volume_is_finite():
    y = zscore_nonzero(np.ones((3, 3, 3), dtype=np.float32))
    assert np.isfinite(y).all()

def test_pipeline_and_synchronized_flip():
    image = np.arange(2*3*4*5, dtype=np.float32).reshape(2, 3, 4, 5) + 1
    mask = np.zeros((3, 4, 5), dtype=np.int16); mask[0, 0, 0] = 2
    out, labels = MRIPreprocessingPipeline()(image, mask)
    assert out.shape == image.shape and labels.dtype == np.int64
    flipped_image, flipped_mask = flip_volume_pair(out, labels, axis=0)
    assert flipped_image.shape == out.shape and flipped_mask[-1, 0, 0] == 2

def test_pipeline_rejects_noninteger_mask():
    with pytest.raises(TypeError):
        MRIPreprocessingPipeline()(np.ones((1, 2, 2, 2)), np.zeros((2, 2, 2), dtype=float))
