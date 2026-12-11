# Pretrained ResNet

Adapt a torchvision backbone to a new label set.

```python
from torchvision.models import resnet18, ResNet18_Weights
from torch import nn
model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)
```

Use the preprocessing associated with the selected weights and set `num_classes` to the dataset class count.