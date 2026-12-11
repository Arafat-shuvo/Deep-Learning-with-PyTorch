# Early Stopping

Stop training when validation performance stops improving for a chosen patience window.

```python
best_loss = float("inf")
patience, bad_epochs = 5, 0

for epoch in range(100):
    train_one_epoch()
    val_loss = validate()
    if val_loss < best_loss:
        best_loss, bad_epochs = val_loss, 0
        save_checkpoint("best.pt")
    else:
        bad_epochs += 1
    if bad_epochs >= patience:
        break
```

The example assumes `train_one_epoch`, `validate`, and `save_checkpoint` are defined by the project.