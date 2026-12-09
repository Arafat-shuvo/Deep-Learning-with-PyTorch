# Confusion Matrix

A confusion matrix summarizes predicted versus true classes.

```python
from sklearn.metrics import confusion_matrix, classification_report

y_true = [0, 1, 2, 1, 0]
y_pred = [0, 2, 2, 1, 0]
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, zero_division=0))
```

For imbalanced datasets, inspect per-class precision, recall, and support instead of accuracy alone.