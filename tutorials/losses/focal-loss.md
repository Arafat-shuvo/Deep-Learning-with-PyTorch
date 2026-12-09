# Focal Loss

Focal loss down-weights easy examples so training can focus on hard examples.

```python
import torch.nn.functional as F

def focal_loss(logits, targets, gamma=2.0):
    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = (-ce).exp()
    return (((1 - pt) ** gamma) * ce).mean()
```

This multiclass example omits optional alpha class weights; validate gamma and weighting on a held-out split.