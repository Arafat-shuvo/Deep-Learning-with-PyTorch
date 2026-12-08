"""
12. Broadcasting

Concept:
    Broadcasting lets PyTorch do element-wise operations on tensors of different
    shapes without copying data.

Rules (compare shapes from the last dimension backwards):
    1. Dimensions are compatible if they are equal, or one of them is 1.
    2. Missing dimensions on the left are treated as 1.
    3. The result takes the larger size in each dimension.
"""
import torch

# ---------- Scalar ----------
a = torch.tensor([1.0, 2.0, 3.0])
print('vector + scalar:', a + 10)

# ---------- (2, 3) + (3,) ----------
m = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
row = torch.tensor([10.0, 20.0, 30.0])
print('\n(2,3) + (3,):\n', m + row)                 # row is added to every row

# ---------- (2, 3) + (2, 1) ----------
col = torch.tensor([[100.0], [200.0]])
print('\n(2,3) + (2,1):\n', m + col)                 # column is added to every column

# ---------- (3, 1) + (1, 4) -> (3, 4) ----------
x = torch.tensor([[1], [2], [3]])
y = torch.tensor([[10, 20, 30, 40]])
print('\n(3,1) + (1,4):\n', x + y)

# ---------- Same thing with explicit expand ----------
print('\nexpand gives the same:', torch.equal(x + y, x.expand(3, 4) + y.expand(3, 4)))

# ---------- Incompatible shapes ----------
try:
    torch.ones(2, 3) + torch.ones(2)
except RuntimeError as e:
    print('\nCannot broadcast (2,3) with (2,):', e)

# ---------- Practical use: normalize each column ----------
data = torch.tensor([[1.0, 200.0],
                     [2.0, 400.0],
                     [3.0, 600.0]])
mean = data.mean(dim=0)                              # shape (2,)
std = data.std(dim=0)                                # shape (2,)
normalized = (data - mean) / std                     # broadcasting (3,2) with (2,)
print('\nnormalized:\n', normalized)
print('column means ~ 0:', normalized.mean(dim=0))

# ---------- Watch out: accidental broadcasting ----------
pred = torch.randn(5, 1)
target = torch.randn(5)
print('\n(5,1) - (5,) gives', (pred - target).shape, ' <- (5,5), probably a bug!')
