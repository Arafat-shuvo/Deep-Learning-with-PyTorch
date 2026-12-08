"""
10. Tensor Operations

Concept:
    Element-wise math, reductions (sum, mean, max ...), comparisons and joining tensors.
"""
import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

# ---------- Element-wise arithmetic ----------
print('a + b :', a + b)
print('a - b :', a - b)
print('a * b :', a * b)               # element-wise, NOT matrix multiplication
print('a / b :', a / b)
print('a ** 2:', a ** 2)
print('a + 10:', a + 10)

# ---------- In-place operations (end with _) ----------
c = a.clone()
c.add_(5)
print('\nin-place add_ :', c)

# ---------- Math functions ----------
x = torch.tensor([1.0, 4.0, 9.0])
print('\nsqrt :', torch.sqrt(x))
print('exp  :', torch.exp(torch.tensor([0.0, 1.0])))
print('log  :', torch.log(x))
print('abs  :', torch.abs(torch.tensor([-1.0, 2.0])))
print('clamp:', torch.clamp(torch.tensor([-5.0, 0.5, 5.0]), min=0.0, max=1.0))

# ---------- Reductions ----------
m = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
print('\nsum all      :', m.sum())
print('sum dim=0    :', m.sum(dim=0))                 # per column
print('sum dim=1    :', m.sum(dim=1))                 # per row
print('mean         :', m.mean())
print('std          :', m.std())
print('max          :', m.max(), '| argmax:', m.argmax())
print('min dim=1    :', m.min(dim=1).values)
print('keepdim shape:', m.sum(dim=1, keepdim=True).shape)   # (2, 1)
print('cumsum       :', torch.cumsum(a, dim=0))
print('prod         :', torch.prod(a))

# ---------- Comparison ----------
print('\na > 1.5     :', a > 1.5)
print('equal      :', torch.equal(a, a.clone()))
print('allclose   :', torch.allclose(a, a + 1e-9))

# ---------- Sorting ----------
s = torch.tensor([3.0, 1.0, 2.0])
values, indices = torch.sort(s, descending=True)
print('\nsorted:', values, '| indices:', indices)
print('topk 2:', torch.topk(s, 2))

# ---------- Joining tensors ----------
print('\ncat   dim=0:', torch.cat([a, b], dim=0).shape)         # (6,)
print('stack dim=0:', torch.stack([a, b], dim=0).shape)         # (2, 3) new dimension
