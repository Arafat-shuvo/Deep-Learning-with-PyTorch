# Dice Score for Segmentation

Dice measures overlap between predicted and reference masks.

```python
import torch

def dice_score(pred, target, eps=1e-7):
    pred = pred.float().reshape(-1)
    target = target.float().reshape(-1)
    intersection = (pred * target).sum()
    return (2 * intersection + eps) / (pred.sum() + target.sum() + eps)
```

For multiclass segmentation, compute per-class scores and clearly define background handling and empty-mask behavior.