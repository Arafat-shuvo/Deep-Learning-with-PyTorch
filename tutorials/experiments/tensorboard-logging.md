# TensorBoard Logging

TensorBoard helps inspect loss curves and scalar metrics.

```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter("runs/experiment-001")
for epoch in range(num_epochs):
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/validation", val_loss, epoch)
writer.close()
```

Use unique run directories and record configuration details alongside metrics.