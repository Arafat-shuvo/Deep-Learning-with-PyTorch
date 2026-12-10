# Add autograd fundamentals

PyTorch records operations on tensors requiring gradients and computes derivatives with backward().

## Example

```python
import torch
x = torch.tensor(3.0, requires_grad=True)
y = x**2 + 2*x + 1
y.backward()
print(x.grad)  # derivative 2*x + 2 = 8
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
