# Dropout Regularization

Dropout randomly masks activations during training to reduce co-adaptation.

```python
import torch.nn as nn

classifier = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(64, 10),
)
```

Dropout is active in `train()` mode and disabled by `eval()`. Tune its probability using validation data.