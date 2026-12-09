# DistributedDataParallel Overview

DDP synchronizes gradients across processes for multi-GPU training.

```python
from torch.nn.parallel import DistributedDataParallel as DDP
model = DDP(model, device_ids=[local_rank])
```

A complete setup must initialize and destroy the process group, assign each process its device, and use a DistributedSampler.