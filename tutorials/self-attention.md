# Add scaled dot-product self-attention example

Self-attention computes query-key similarities, scales scores, applies softmax, and mixes values.

## Example

```python
import torch
import math
q, k, v = [torch.randn(2, 8, 32) for _ in range(3)]
scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
weights = scores.softmax(dim=-1)
context = weights @ v
print(context.shape, weights.shape)
```

## Notes
- Record library versions, hardware, and random seeds.
- Reproducibility may still vary across hardware and backend implementations.
