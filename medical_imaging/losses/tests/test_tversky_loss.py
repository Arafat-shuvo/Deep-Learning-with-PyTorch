import pytest
import torch
from medical_imaging.losses import TverskyLoss, FocalTverskyLoss

def test_perfect_multiclass_prediction_near_zero():
    target = torch.tensor([[[0, 1], [2, 1]]])
    logits = torch.full((1, 3, 2, 2), -10.0)
    logits.scatter_(1, target.unsqueeze(1), 10.0)
    assert TverskyLoss()(logits, target).item() < 1e-5

def test_binary_loss_and_gradient_are_finite():
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    target = torch.randint(0, 2, (2, 8, 8))
    loss = FocalTverskyLoss()(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()

def test_multiclass_background_exclusion():
    logits = torch.randn(1, 3, 4, 4)
    target = torch.randint(0, 3, (1, 4, 4))
    loss = TverskyLoss(include_background=False)(logits, target)
    assert torch.isfinite(loss)

def test_invalid_target_shape_rejected():
    with pytest.raises(ValueError):
        TverskyLoss()(torch.randn(1, 3, 4, 4), torch.randn(1, 2, 4, 4))
