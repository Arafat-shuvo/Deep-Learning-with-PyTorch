# Common Loss Functions

Choose a loss that matches the task and output representation.

```python
import torch.nn as nn

binary_loss = nn.BCEWithLogitsLoss()
multiclass_loss = nn.CrossEntropyLoss()
regression_loss = nn.MSELoss()
robust_regression_loss = nn.SmoothL1Loss()
```

`CrossEntropyLoss` expects unnormalized logits and integer class labels. `BCEWithLogitsLoss` combines sigmoid and binary cross-entropy in a numerically stable operation.