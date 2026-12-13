"""Tversky and focal Tversky losses for binary and multiclass segmentation."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class TverskyLoss(nn.Module):
    """Tversky loss from logits with class-wise overlap aggregation.

    alpha weights false positives and beta weights false negatives. For
    multiclass tasks, logits are (N,C,...) and targets are (N,...), or
    one-hot targets matching logits. For binary tasks, use one logit channel
    and integer/binary targets shaped (N,...), or (N,1,...).
    """
    def __init__(self, alpha: float = 0.3, beta: float = 0.7,
                 smooth: float = 1e-6, include_background: bool = True,
                 gamma: float | None = None):
        super().__init__()
        if alpha < 0 or beta < 0 or alpha + beta == 0:
            raise ValueError("alpha and beta must be non-negative and not both zero")
        if smooth <= 0:
            raise ValueError("smooth must be positive")
        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be positive")
        self.alpha, self.beta, self.smooth = float(alpha), float(beta), float(smooth)
        self.include_background, self.gamma = include_background, gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim < 3:
            raise ValueError("logits must have shape (N,C,...) with at least one spatial dimension")
        n, channels = logits.shape[:2]
        if target.shape[0] != n:
            raise ValueError("target batch dimension must match logits")
        if channels == 1:
            probs = torch.sigmoid(logits)
            if target.ndim == logits.ndim and target.shape[1] == 1:
                target = target[:, 0]
            if target.shape != (n, *logits.shape[2:]):
                raise ValueError("binary target must have shape (N,...) or (N,1,...)")
            one_hot = target.unsqueeze(1).to(dtype=probs.dtype)
        else:
            probs = torch.softmax(logits, dim=1)
            if target.shape == logits.shape:
                one_hot = target.to(dtype=probs.dtype)
            elif target.shape == (n, *logits.shape[2:]):
                if target.is_floating_point() and not torch.equal(target, target.round()):
                    raise ValueError("class-index targets must contain integer class IDs")
                if target.numel() and (target.min() < 0 or target.max() >= channels):
                    raise ValueError("target contains a class ID outside [0, num_classes)")
                one_hot = F.one_hot(target.long(), num_classes=channels).movedim(-1, 1).to(probs.dtype)
            else:
                raise ValueError("multiclass target must be class indices (N,...) or one-hot (N,C,...)")
        dims = tuple(range(2, probs.ndim))
        tp = (probs * one_hot).sum(dim=dims)
        fp = (probs * (1.0 - one_hot)).sum(dim=dims)
        fn = ((1.0 - probs) * one_hot).sum(dim=dims)
        score = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss = 1.0 - score
        if self.gamma is not None:
            loss = loss.pow(self.gamma)
        if channels > 1 and not self.include_background:
            loss = loss[:, 1:]
        return loss.mean()

class FocalTverskyLoss(TverskyLoss):
    """Focal Tversky loss: (1 - TverskyIndex) ** gamma."""
    def __init__(self, alpha: float = 0.3, beta: float = 0.7,
                 gamma: float = 0.75, smooth: float = 1e-6,
                 include_background: bool = True):
        super().__init__(alpha=alpha, beta=beta, smooth=smooth,
                         include_background=include_background, gamma=gamma)
