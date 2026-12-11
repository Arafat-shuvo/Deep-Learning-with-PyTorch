# Imbalanced Classification

Class imbalance can make accuracy misleading. Consider class-weighted losses, careful sampling, and per-class metrics.

```python
import torch
import torch.nn as nn

class_weights = torch.tensor([1.0, 3.5, 2.0])
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

Compute weights from the training split only and evaluate on an untouched, representative test set.