"""Loss functions for medical image segmentation."""
from .tversky_loss import TverskyLoss, FocalTverskyLoss
__all__ = ["TverskyLoss", "FocalTverskyLoss"]
