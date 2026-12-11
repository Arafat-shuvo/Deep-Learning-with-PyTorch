# Tensor Data Types

Tensor dtype controls numerical precision and memory use.

```python
import torch

features = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
labels = torch.tensor([0, 1], dtype=torch.long)
features = features.to(dtype=torch.float16)
```

Classification class indices are typically `torch.long`; ensure model inputs use a dtype supported by the selected layers and device.