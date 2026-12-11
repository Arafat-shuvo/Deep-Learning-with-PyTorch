# Embedding Layers

Embeddings map integer category IDs to trainable dense vectors.

```python
import torch
import torch.nn as nn
embedding = nn.Embedding(num_embeddings=500, embedding_dim=32)
category_ids = torch.tensor([2, 15, 21])
vectors = embedding(category_ids)
```

IDs must be integers in range. Reserve and document IDs for unknown or padding categories when needed.