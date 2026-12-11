# Demonstrate gradient clipping

Clip the global gradient norm after backward() and before optimizer.step().

## Example

```python
import torch
optimizer.zero_grad(set_to_none=True)
loss = criterion(model(inputs), targets)
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
print("gradient norm before clipping:", float(norm))
```

## Notes
- Check the metric definition and averaging strategy.
- Validate behavior on a held-out split.
- Record relevant training settings for reproducibility.
