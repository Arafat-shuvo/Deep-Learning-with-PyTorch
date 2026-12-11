# Add CUDA mixed precision training example

Autocast selects lower precision operations; GradScaler helps prevent float16 underflow.

## Example

```python
import torch
scaler = torch.amp.GradScaler("cuda")
optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = criterion(model(inputs), targets)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## Notes
- Check the metric definition and averaging strategy.
- Validate behavior on a held-out split.
- Record relevant training settings for reproducibility.
