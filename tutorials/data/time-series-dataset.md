# Time-Series Window Dataset

Sliding windows convert a continuous series into input-target pairs.

```python
from torch.utils.data import Dataset
class WindowDataset(Dataset):
    def __init__(self, values, window):
        self.values, self.window = values, window
    def __len__(self):
        return len(self.values) - self.window
    def __getitem__(self, i):
        return self.values[i:i+self.window], self.values[i+self.window]
```

Split chronologically before fitting scalers or generating windows to prevent future-data leakage.