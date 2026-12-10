# Add CSV custom Dataset template

A custom Dataset can load tabular features and labels from a CSV file.

## Example

```python
import torch
class CSVDataset(torch.utils.data.Dataset):
    def __init__(self, frame, target):
        self.y = torch.tensor(frame.pop(target).to_numpy(), dtype=torch.long)
        self.x = torch.tensor(frame.to_numpy(), dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
