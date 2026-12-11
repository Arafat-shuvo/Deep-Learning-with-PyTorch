# Custom Collate Functions

A custom `collate_fn` lets a DataLoader batch variable-length or structured examples.

```python
from torch.nn.utils.rnn import pad_sequence
import torch

def collate_sequences(batch):
    sequences, labels = zip(*batch)
    padded = pad_sequence(sequences, batch_first=True)
    return padded, torch.tensor(labels)
```

For padded sequences, also return lengths or a mask when the model needs to distinguish padding from real values.