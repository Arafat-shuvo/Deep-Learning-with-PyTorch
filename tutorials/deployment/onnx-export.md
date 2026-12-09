# Export a Model to ONNX

ONNX can help move a trained model into compatible inference runtimes.

```python
import torch

model.eval()
example = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, example, "model.onnx",
    input_names=["image"], output_names=["logits"],
    opset_version=17,
)
```

Check dynamic dimensions, supported operators, and numerical parity in the target runtime.