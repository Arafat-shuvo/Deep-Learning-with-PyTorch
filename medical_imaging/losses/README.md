# Tversky and Focal Tversky Loss

Tversky overlap is a Dice-like measure with separately weighted false positives and false negatives:

    TI = (TP + smooth) / (TP + alpha*FP + beta*FN + smooth)
    TverskyLoss = 1 - TI
    FocalTverskyLoss = (1 - TI) ** gamma

Here alpha controls the false-positive penalty and beta controls the false-negative penalty. Increasing beta relative to alpha emphasizes missed foreground voxels, which can be useful for highly imbalanced lesion segmentation. This implementation computes per-sample, per-class scores and averages the resulting losses.

## Example

    import torch
    from medical_imaging.losses import TverskyLoss, FocalTverskyLoss
    logits = torch.randn(2, 4, 32, 64, 64, requires_grad=True)
    labels = torch.randint(0, 4, (2, 32, 64, 64))
    loss = FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=0.75,
                            include_background=False)(logits, labels)
    loss.backward()

The API accepts raw logits. It applies sigmoid for one-channel binary output and softmax for multiclass output. Targets are class-index masks (N,...) or one-hot masks matching logits. Do not apply sigmoid/softmax to logits before calling the loss.
