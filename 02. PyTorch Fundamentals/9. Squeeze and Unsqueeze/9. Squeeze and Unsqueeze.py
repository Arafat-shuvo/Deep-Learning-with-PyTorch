"""
09. Squeeze and Unsqueeze

Concept:
    unsqueeze(dim): add a dimension of size 1 at position dim
    squeeze(dim)  : remove a dimension of size 1 (only if its size is 1)
    Used to add a batch dimension or to make shapes compatible for broadcasting.
"""
import torch

x = torch.tensor([1, 2, 3])
print('x:', x.shape)                                  # (3,)

# ---------- unsqueeze ----------
print('unsqueeze(0):', x.unsqueeze(0).shape)         # (1, 3) row vector
print('unsqueeze(1):', x.unsqueeze(1).shape)         # (3, 1) column vector
print('unsqueeze(-1):', x.unsqueeze(-1).shape)       # (3, 1)
print('x[None, :]   :', x[None, :].shape)            # indexing with None does the same

# ---------- squeeze ----------
y = torch.zeros(1, 3, 1, 2)
print('\ny:', y.shape)
print('squeeze()   :', y.squeeze().shape)            # removes all size-1 dims -> (3, 2)
print('squeeze(0)  :', y.squeeze(0).shape)           # (3, 1, 2)
print('squeeze(1)  :', y.squeeze(1).shape)           # unchanged, dim 1 has size 3

# ---------- Use case 1: add a batch dimension ----------
image = torch.randn(3, 224, 224)                     # a single image (C, H, W)
batch = image.unsqueeze(0)                           # (1, 3, 224, 224)
print('\nsingle image -> batch:', image.shape, '->', batch.shape)

# ---------- Use case 2: broadcasting ----------
a = torch.tensor([1, 2, 3])        # (3,)
b = torch.tensor([10, 20])         # (2,)
print('\nOuter sum (3,1) + (1,2):\n', a.unsqueeze(1) + b.unsqueeze(0))

# ---------- Use case 3: remove the extra dim of a model output ----------
pred = torch.randn(8, 1)                             # model output (batch, 1)
print('\nprediction shape:', pred.shape, '->', pred.squeeze(1).shape)
