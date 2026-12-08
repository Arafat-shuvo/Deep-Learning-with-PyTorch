"""
03. Tensors and Their Properties

Concept:
    A tensor is an n-dimensional array that can live on CPU or GPU and supports
    automatic differentiation.
    Important properties: shape, dtype, device, ndim, numel, requires_grad.
"""
import torch

t = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

print('Tensor:\n', t)
print('shape             :', t.shape)        # torch.Size([2, 3])
print('size()            :', t.size())
print('ndim              :', t.ndim)         # number of dimensions
print('number of elements:', t.numel())       # 6
print('dtype             :', t.dtype)         # torch.float32
print('device            :', t.device)        # cpu
print('requires_grad     :', t.requires_grad)
print('bytes per element :', t.element_size())
print('is floating point :', t.is_floating_point())

# ---------- Data types ----------
a = torch.tensor([1, 2, 3])
print('\nInteger list gives:', a.dtype)      # torch.int64
b = a.to(torch.float32)                      # same as a.float()
c = torch.tensor([1, 2, 3], dtype=torch.float64)
print('Converted:', b.dtype, '| explicit:', c.dtype)

# ---------- Getting Python values out of a tensor ----------
s = torch.tensor(42.5)
print('item():', s.item())                    # works only for 1-element tensors
print('tolist():', t.tolist())
print('numpy():\n', t.numpy())                  # CPU tensors only

# ---------- requires_grad ----------
w = torch.tensor([1.0, 2.0], requires_grad=True)
print('\nw.requires_grad:', w.requires_grad, '| w.grad_fn:', w.grad_fn)  # None for a leaf
print('(w * 2).grad_fn:', (w * 2).grad_fn)
