# Explain tensor broadcasting

Broadcasting aligns dimensions from the right; dimensions must match or be 1.

## Example

```python
import torch
matrix = torch.ones(2, 3)
row = torch.tensor([1., 2., 3.])
column = torch.tensor([[10.], [20.]])
print((matrix + row).shape)
print((matrix + column).shape)
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
