# Clarify model evaluation mode

model.eval() changes Dropout and BatchNorm behavior; inference_mode disables autograd.

## Example

```python
import torch
model.eval()
correct = total = 0
with torch.inference_mode():
    for features, labels in validation_loader:
        pred = model(features.to(device)).argmax(dim=1)
        correct += (pred.cpu() == labels).sum().item()
        total += labels.numel()
print("accuracy:", correct / total)
```

## Practical notes
- Check tensor shapes and dtypes before training.
- Keep model parameters and input batches on the same device.
- Validate on held-out data and record experiment settings.
