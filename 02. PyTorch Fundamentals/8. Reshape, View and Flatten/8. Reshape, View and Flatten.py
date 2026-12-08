"""
08. Reshape, View and Flatten

Concept:
    reshape() and view() change the shape without changing the data.
    view() needs a contiguous tensor and always shares memory.
    reshape() works on any tensor (copies only if it must).
    flatten() collapses dimensions into one.
"""
import torch

x = torch.arange(12)
print('x         :', x, x.shape)

# ---------- reshape and view ----------
r = x.reshape(3, 4)
v = x.view(3, 4)
print('reshape(3, 4):\n', r)
print('reshape(-1, 6):', x.reshape(-1, 6).shape)   # -1 means infer this dimension

# view shares memory with the original
v[0, 0] = 100
print('\nAfter v[0, 0] = 100, x[0] =', x[0].item())

# ---------- contiguity ----------
t = r.t()                                           # transpose is not contiguous
print('\ntransposed is contiguous:', t.is_contiguous())
try:
    t.view(12)
except RuntimeError as e:
    print('view() failed on non-contiguous tensor.')
print('reshape works      :', t.reshape(12).shape)
print('contiguous().view():', t.contiguous().view(12).shape)

# ---------- flatten ----------
img = torch.randn(2, 3, 4, 4)                       # (N, C, H, W)
print('\nflatten all        :', img.flatten().shape)               # (96,)
print('flatten(start_dim=1):', img.flatten(start_dim=1).shape)   # (2, 48) keeps the batch
print('nn.Flatten         :', torch.nn.Flatten()(img).shape)      # same, as a layer

# ---------- permute (reorder dimensions) ----------
nhwc = img.permute(0, 2, 3, 1)                      # (N, C, H, W) -> (N, H, W, C)
print('\npermute:', img.shape, '->', nhwc.shape)
