"""
06. Tensor Creation

Concept:
    There are many ways to create tensors: from data, with fixed values,
    with ranges, with random numbers, or by copying the shape of another tensor.
"""
import numpy as np
import torch

# ---------- From data ----------
print('From list      :', torch.tensor([1, 2, 3]))
print('Nested list    :\n', torch.tensor([[1, 2], [3, 4]]))
print('With dtype     :', torch.tensor([1, 2, 3], dtype=torch.float32))

# ---------- From NumPy (shares memory!) ----------
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)
arr[0] = 100.0
print('\nfrom_numpy shares memory:', t)          # first element is 100.
t_copy = torch.tensor(arr)                         # torch.tensor makes a copy

# ---------- Fixed values ----------
print('\nzeros :\n', torch.zeros(2, 3))
print('ones  :\n', torch.ones(2, 3))
print('full  :\n', torch.full((2, 3), 7.0))
print('eye   :\n', torch.eye(3))

# ---------- Ranges ----------
print('\narange(0, 10, 2):', torch.arange(0, 10, 2))
print('linspace(0, 1, 5):', torch.linspace(0, 1, 5))

# ---------- Random ----------
torch.manual_seed(42)                              # reproducible results
print('\nrand (uniform 0-1):\n', torch.rand(2, 3))
print('randn (normal)    :\n', torch.randn(2, 3))
print('randint 0..9      :\n', torch.randint(0, 10, (2, 3)))
print('randperm(5)       :', torch.randperm(5))

# ---------- Like another tensor ----------
base = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print('\nzeros_like:\n', torch.zeros_like(base))
print('ones_like :\n', torch.ones_like(base))
print('rand_like :\n', torch.rand_like(base))

# ---------- Empty (uninitialized values, do not read them before writing) ----------
print('\nempty shape:', torch.empty(2, 2).shape)
