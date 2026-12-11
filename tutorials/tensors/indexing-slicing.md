# Tensor Indexing and Slicing

Indexing selects elements, rows, columns, or regions without writing explicit loops.

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)
first_batch = x[0]
all_batches_first_column = x[:, 0, :]
region = x[:, 1:, 1:3]
```

Remember that advanced indexing may create copies, while basic slicing often returns views.