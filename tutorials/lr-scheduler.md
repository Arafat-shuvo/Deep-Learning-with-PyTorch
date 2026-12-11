# Add learning rate scheduler example

Schedulers adjust learning rates; ReduceLROnPlateau should receive a validation metric.

## Example

```python
import torch
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=3)
for epoch in range(num_epochs):
    train_one_epoch(...)
    val_loss = validate(...)
    scheduler.step(val_loss)
```

## Notes
- Check the metric definition and averaging strategy.
- Validate behavior on a held-out split.
- Record relevant training settings for reproducibility.
