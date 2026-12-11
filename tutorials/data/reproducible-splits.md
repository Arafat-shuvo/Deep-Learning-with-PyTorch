# Reproducible Dataset Splits

Use a seeded generator to make random splits repeatable.

```python
import torch
from torch.utils.data import random_split

generator = torch.Generator().manual_seed(42)
train_set, val_set, test_set = random_split(dataset, [0.7, 0.15, 0.15], generator=generator)
```

For medical or grouped data, split by patient or subject rather than by individual image or slice to prevent leakage.