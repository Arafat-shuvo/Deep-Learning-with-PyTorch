# Batch Normalization

Batch normalization normalizes intermediate activations and learns scale and shift parameters.

```python
import torch.nn as nn

block = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(32),
    nn.ReLU(inplace=True),
)
```

Remember to switch between `train()` and `eval()` so running statistics are handled correctly.