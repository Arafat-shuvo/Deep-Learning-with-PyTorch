# Add multiclass classification example

For mutually exclusive classes, output raw logits and use CrossEntropyLoss with integer class labels.

## Example

```python
import torch
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 4))
criterion = nn.CrossEntropyLoss()
logits = model(torch.randn(8, 10))
labels = torch.randint(0, 4, (8,))
loss = criterion(logits, labels)
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
