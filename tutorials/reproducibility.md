# Add reproducibility utilities

Seed random number generators and document hardware and software versions.

## Example

```python
import torch
import random, numpy as np, torch
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

## Notes
- Record library versions, hardware, and random seeds.
- Reproducibility may still vary across hardware and backend implementations.
