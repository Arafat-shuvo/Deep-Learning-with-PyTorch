# Implement linear regression example

A minimal regression model uses nn.Linear, MSELoss, and an optimizer.

## Example

```python
import torch
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
loss_fn = nn.MSELoss()
for _ in range(200):
    optimizer.zero_grad()
    loss = loss_fn(model(features), targets)
    loss.backward()
    optimizer.step()
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
