# Weight Initialization

Initialization affects signal and gradient flow at the start of training.

```python
import torch.nn as nn

layer = nn.Linear(128, 64)
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
nn.init.zeros_(layer.bias)
```

Use initialization suited to the activation function, and avoid reinitializing pretrained weights unintentionally.