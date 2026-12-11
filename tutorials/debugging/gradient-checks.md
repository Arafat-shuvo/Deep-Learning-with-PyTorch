# Gradient Checks

Inspect gradients to catch disconnected graphs or unstable training.

```python
loss.backward()
for name, parameter in model.named_parameters():
    if parameter.grad is None:
        print(name, "has no gradient")
    else:
        print(name, parameter.grad.norm().item())
```

Use anomaly detection temporarily for difficult autograd errors.