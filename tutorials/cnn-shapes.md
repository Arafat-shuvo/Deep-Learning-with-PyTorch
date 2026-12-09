# Add CNN architecture and tensor shape walkthrough

Convolutional image tensors use NCHW layout: batch, channels, height, width.

## Example

```python
import torch
cnn = torch.nn.Sequential(
    torch.nn.Conv2d(1, 16, kernel_size=3, padding=1), torch.nn.ReLU(),
    torch.nn.MaxPool2d(2), torch.nn.Flatten(),
    torch.nn.Linear(16 * 14 * 14, 10))
logits = cnn(torch.randn(8, 1, 28, 28))
print(logits.shape)  # (8, 10)
```

## Notes
- Verify tensor shapes and data types.
- Keep preprocessing consistent between training and inference.
- Record the dataset split and experiment configuration.
