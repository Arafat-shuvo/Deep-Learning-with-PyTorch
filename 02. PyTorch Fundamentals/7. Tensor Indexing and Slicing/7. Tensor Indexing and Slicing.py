"""
07. Tensor Indexing and Slicing

Concept:
    Tensors are indexed like NumPy arrays: tensor[row, column].
    Slicing uses start:stop:step. Slices are views, so they share memory.
"""
import torch

x = torch.arange(1, 13).reshape(3, 4)
print('x =\n', x)

# ---------- Basic indexing ----------
print('\nx[0]      :', x[0])          # first row
print('x[1, 2]   :', x[1, 2])       # single element
print('x[-1]     :', x[-1])         # last row
print('x[-1, -1] :', x[-1, -1])     # last element

# ---------- Slicing ----------
print('\nx[:, 0]   :', x[:, 0])      # first column
print('x[1:, :2] :\n', x[1:, :2])   # rows 1.., columns 0-1
print('x[::2]    :\n', x[::2])      # every second row
print('x[..., -1]:', x[..., -1])    # ellipsis: last column

# ---------- Slices are views ----------
view = x[0, :2]
view[0] = 99
print('\nAfter changing the slice, x[0, 0] =', x[0, 0].item())

# ---------- Boolean mask ----------
y = torch.tensor([5, -2, 7, -9, 0])
mask = y > 0
print('\nmask      :', mask)
print('y[mask]   :', y[mask])         # only positive values
y[y < 0] = 0                        # assign using a mask
print('negatives replaced:', y)

# ---------- Fancy (list) indexing ----------
z = torch.tensor([10, 20, 30, 40, 50])
print('\nz[[0, 2, 4]]:', z[[0, 2, 4]])
print('index_select :', torch.index_select(z, 0, torch.tensor([1, 3])))

# ---------- where ----------
print('\ntorch.where:', torch.where(z > 25, z, torch.zeros_like(z)))

# ---------- Index of max, then use it ----------
scores = torch.tensor([0.1, 0.7, 0.2])
print('\nargmax:', scores.argmax().item())
