# SGD, Momentum, and Adam

Compare three common optimizers and understand their update behavior.

```python
import torch

model = torch.nn.Linear(10, 1)
optimizers = {
    "sgd": torch.optim.SGD(model.parameters(), lr=1e-2),
    "momentum": torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9),
    "adam": torch.optim.Adam(model.parameters(), lr=1e-3),
}
```

Use the same model, data split, seed, and training budget when comparing optimizers. Track validation metrics rather than training loss alone.