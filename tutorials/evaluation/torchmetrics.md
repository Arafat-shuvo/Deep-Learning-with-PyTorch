# Metrics with TorchMetrics

TorchMetrics provides stateful metric objects that can aggregate results across batches.

```python
from torchmetrics.classification import MulticlassAccuracy

metric = MulticlassAccuracy(num_classes=4, average="macro")
for images, targets in loader:
    logits = model(images)
    metric.update(logits, targets)
score = metric.compute()
```

Reset metric state between independent evaluation runs and use the averaging scheme appropriate to the task.