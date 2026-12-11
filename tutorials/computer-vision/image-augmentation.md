# Image Augmentation

Apply stochastic augmentation to training images while keeping validation and test preprocessing deterministic.

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
```

Choose augmentations that preserve label meaning; for medical images, validate domain appropriateness with subject-matter knowledge.