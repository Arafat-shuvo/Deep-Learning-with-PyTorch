# Save and Load State Dictionaries

Prefer saving a model's learned parameters with `state_dict`.

```python
torch.save(model.state_dict(), "weights.pt")
model = MyModel()
state = torch.load("weights.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()
```

Instantiate the same architecture before loading. Keep checkpoints from trusted sources and document the model configuration.