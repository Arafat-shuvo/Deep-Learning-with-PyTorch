# Transformer Encoder

A Transformer encoder combines self-attention, feed-forward layers, residual connections, and normalization.

```python
import torch.nn as nn
layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, batch_first=True)
encoder = nn.TransformerEncoder(layer, num_layers=3)
```

With `batch_first=True`, input shape is `(batch, sequence, features)`. Supply masks when padding or causal constraints apply.