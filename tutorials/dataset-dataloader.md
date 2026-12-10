# Demonstrate Dataset and DataLoader

Dataset defines sample access; DataLoader handles batching, shuffling, and workers.

## Example

```python
import torch
class ToyDataset(torch.utils.data.Dataset):
    def __len__(self): return 100
    def __getitem__(self, index):
        return torch.tensor([index], dtype=torch.float32), index % 2

loader = torch.utils.data.DataLoader(ToyDataset(), batch_size=16, shuffle=True)
```

## Practical notes
- Check input and output tensor shapes before training.
- Keep model parameters and input batches on the same device.
- Evaluate on held-out data and record the random seed.
