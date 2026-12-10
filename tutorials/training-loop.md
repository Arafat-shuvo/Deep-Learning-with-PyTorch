# Add reusable training loop

A robust loop clears gradients, computes loss, backpropagates, and updates parameters.

## Example

```python
import torch
model.train()
for features, labels in train_loader:
    features, labels = features.to(device), labels.to(device)
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(features), labels)
    loss.backward()
    optimizer.step()
```

## Practical notes
- Check tensor shapes and dtypes before training.
- Keep model parameters and input batches on the same device.
- Validate on held-out data and record experiment settings.
