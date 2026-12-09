# Add checkpoint save and restore example

Save state_dict values rather than serializing an entire model object.

## Example

```python
import torch
torch.save({"epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict()}, "checkpoint.pt")
state = torch.load("checkpoint.pt", map_location=device, weights_only=True)
model.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
```

## Notes
- Verify tensor shapes and data types.
- Keep preprocessing consistent between training and inference.
- Record the dataset split and experiment configuration.
