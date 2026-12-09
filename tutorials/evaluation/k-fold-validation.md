# K-Fold Cross-Validation

K-fold validation estimates performance across multiple train-validation partitions.

```python
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(kf.split(samples)):
    train_fold = [samples[i] for i in train_idx]
    val_fold = [samples[i] for i in val_idx]
```

For grouped or temporal datasets, use group-aware or time-aware splitters instead of ordinary random folds.