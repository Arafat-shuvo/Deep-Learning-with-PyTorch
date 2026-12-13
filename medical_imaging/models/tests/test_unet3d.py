import pytest
import torch
from medical_imaging.models import UNet3D

def test_output_shape_and_backward():
    model = UNet3D(in_channels=4, num_classes=3, base_channels=2)
    x = torch.randn(1, 4, 17, 19, 21, requires_grad=True)
    y = model(x)
    assert y.shape == (1, 3, 17, 19, 21)
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

def test_invalid_input_rank():
    with pytest.raises(ValueError, match="Expected"):
        UNet3D(base_channels=2)(torch.randn(2, 4, 32, 32))

def test_invalid_channels():
    with pytest.raises(ValueError):
        UNet3D(in_channels=0)
