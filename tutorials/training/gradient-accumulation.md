# Gradient Accumulation

Gradient accumulation simulates a larger effective batch when memory is limited.

```python
accumulation_steps = 4
optimizer.zero_grad(set_to_none=True)
for step, (inputs, targets) in enumerate(loader):
    loss = criterion(model(inputs), targets) / accumulation_steps
    loss.backward()
    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

Handle a final incomplete accumulation window explicitly in production training code.