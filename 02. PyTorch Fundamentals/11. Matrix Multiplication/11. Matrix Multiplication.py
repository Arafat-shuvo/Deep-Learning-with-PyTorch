"""
11. Matrix Multiplication

Concept:
    For A with shape (n, m) and B with shape (m, p), the product C = A @ B has shape (n, p).
    C[i][j] = sum over k of A[i][k] * B[k][j]
    The inner dimensions (m and m) must match.
"""
import torch

# ---------- Dot product (vector . vector) ----------
v1 = torch.tensor([1.0, 2.0, 3.0])
v2 = torch.tensor([4.0, 5.0, 6.0])
print('dot:', torch.dot(v1, v2))                       # 1*4 + 2*5 + 3*6 = 32

# ---------- Matrix x vector ----------
A = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])                     # (2, 3)
print('\nmv:', torch.mv(A, v1))                         # (2,)

# ---------- Matrix x matrix ----------
B = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])                          # (3, 2)
print('\nA @ B:\n', A @ B)                              # (2, 2)
print('torch.mm    :\n', torch.mm(A, B))
print('torch.matmul:\n', torch.matmul(A, B))

# ---------- Element-wise vs matrix multiplication ----------
M = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
N = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
print('\nelement-wise M * N:\n', M * N)
print('matrix       M @ N:\n', M @ N)

# ---------- Manual implementation to understand the formula ----------
def manual_matmul(X, Y):
    n, m = X.shape
    m2, p = Y.shape
    assert m == m2, 'Inner dimensions must match'
    out = torch.zeros(n, p)
    for i in range(n):
        for j in range(p):
            for k in range(m):
                out[i, j] += X[i, k] * Y[k, j]
    return out

print('\nmanual equals built-in:', torch.allclose(manual_matmul(A, B), A @ B))

# ---------- Batch matrix multiplication ----------
batch_a = torch.randn(10, 3, 4)
batch_b = torch.randn(10, 4, 5)
print('\nbmm shape   :', torch.bmm(batch_a, batch_b).shape)    # (10, 3, 5)
print('matmul shape:', (batch_a @ batch_b).shape)

# ---------- Linear layer is a matrix multiplication ----------
x = torch.randn(8, 10)
W = torch.randn(10, 4)
b = torch.randn(4)
print('\nlinear output:', (x @ W + b).shape)               # (8, 4)

# ---------- Shape error ----------
try:
    torch.randn(2, 3) @ torch.randn(2, 3)
except RuntimeError as e:
    print('\nShape mismatch:', e)
