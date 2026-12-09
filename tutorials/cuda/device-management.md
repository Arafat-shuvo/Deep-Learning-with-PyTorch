# Device Management

Move models and batches to the same device before computing predictions.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
for inputs, targets in loader:
    inputs = inputs.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
```

Use pinned-memory DataLoaders when appropriate and keep CPU-only fallbacks available.