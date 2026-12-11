# Freeze and Unfreeze Layers

Freeze a pretrained backbone while training a new task-specific head, then optionally fine-tune selected layers.

```python
for parameter in model.backbone.parameters():
    parameter.requires_grad = False

for parameter in model.classifier.parameters():
    parameter.requires_grad = True
```

Create the optimizer after setting `requires_grad`, or ensure it includes parameters you later unfreeze.