# Dynamic Quantization

Dynamic quantization can reduce model size and improve CPU inference for supported layers.

```python
import torch
import torch.nn as nn

quantized = torch.ao.quantization.quantize_dynamic(
    model.eval(), {nn.Linear}, dtype=torch.qint8
)
```

Benchmark latency and accuracy on the target hardware; operator support varies by model and backend.