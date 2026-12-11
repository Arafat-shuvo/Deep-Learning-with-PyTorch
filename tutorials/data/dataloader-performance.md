# DataLoader Performance

Data loading can become a bottleneck. Tune workers and pinned memory for the target machine.

```python
from torch.utils.data import DataLoader
import torch

loader = DataLoader(
    dataset, batch_size=32, shuffle=True,
    num_workers=4, pin_memory=torch.cuda.is_available(),
    persistent_workers=True,
)
```

Set `persistent_workers` only when `num_workers > 0`; benchmark worker counts rather than assuming more is faster.