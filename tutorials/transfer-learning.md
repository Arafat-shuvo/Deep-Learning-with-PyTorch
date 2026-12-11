# Add transfer learning starter

Freeze a pretrained backbone first, replace its classification head, then optionally fine-tune.

## Example

```python
import torch
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.DEFAULT)
for parameter in model.parameters(): parameter.requires_grad = False
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
```

## Notes
- Verify tensor shapes and data types.
- Keep preprocessing consistent between training and inference.
- Record the dataset split and experiment configuration.
