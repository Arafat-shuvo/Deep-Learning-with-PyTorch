# ROC Curve and AUC

ROC curves compare true-positive and false-positive rates across thresholds.

```python
from sklearn.metrics import roc_auc_score, roc_curve
scores = model_probabilities[:, 1]
auc = roc_auc_score(y_true, scores)
fpr, tpr, thresholds = roc_curve(y_true, scores)
```

For multiclass tasks, state the one-vs-rest or one-vs-one strategy and averaging method.