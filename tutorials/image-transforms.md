# Introduce image preprocessing transforms

Use separate training and evaluation transforms; augment only training samples.

## Example

```python
import torch
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
    transforms.ToTensor()])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor()])
```

## Notes
- Verify tensor shapes and data types.
- Keep preprocessing consistent between training and inference.
- Record the dataset split and experiment configuration.
