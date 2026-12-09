# Reshape, View, and Contiguous Tensors

`view` requires compatible strides; `reshape` may return a view or make a copy.

```python
import torch

x = torch.randn(2, 3, 4)
y = x.transpose(1, 2)
z = y.contiguous().view(2, 12)
```

Use `.contiguous()` when a downstream operation requires contiguous memory, and avoid unnecessary copies in performance-sensitive code.