# Add precision recall and F1 metric example

For imbalanced datasets, report per-class metrics and macro averages rather than accuracy alone.

## Example

```python
import torch
from sklearn.metrics import classification_report, confusion_matrix
model.eval()
preds, targets = [], []
with torch.inference_mode():
    for x, y in validation_loader:
        preds.extend(model(x.to(device)).argmax(1).cpu().tolist())
        targets.extend(y.tolist())
print(confusion_matrix(targets, preds))
print(classification_report(targets, preds, zero_division=0))
```

## Notes
- Check the metric definition and averaging strategy.
- Validate behavior on a held-out split.
- Record relevant training settings for reproducibility.
