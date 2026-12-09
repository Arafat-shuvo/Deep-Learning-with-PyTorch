# Explain reusable nn.Module models

Subclass nn.Module, define layers in __init__, and describe the forward pass in forward().

## Example

```python
import torch
class MLP(torch.nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(n_features, 64),
            torch.nn.ReLU(), torch.nn.Linear(64, n_classes))
    def forward(self, x): return self.layers(x)
```

## Practical notes
- Check tensor shapes and dtypes before training.
- Keep model parameters and input batches on the same device.
- Validate on held-out data and record experiment settings.
