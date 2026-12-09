# no_grad and inference_mode

Disable autograd when computing predictions to reduce memory use.

```python
model.eval()
with torch.inference_mode():
    predictions = model(batch)
```

Use `torch.no_grad()` when tensors created in the block may later participate in grad-tracked computations; `inference_mode()` is more restrictive and often faster for pure inference.