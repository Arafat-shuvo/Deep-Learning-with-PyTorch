# Add tensor basics tutorial

Tensor creation, shape inspection, indexing, reductions, and device transfer.

## Example

```python
import torch
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
print(x.shape, x.dtype)
print(x[0], x[:, 1])
print(x.mean(dim=0))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = x.to(device)
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
