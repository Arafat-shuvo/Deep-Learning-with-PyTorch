"""
11. Matrix Multiplication

Concept:
    For A with shape (n, m) and B with shape (m, p), the product C = A @ B has shape (n, p).
    C[i][j] = sum over k of A[i][k] * B[k][j]
    The inner dimensions (m and m) must match.
"""
# বাংলা ব্যাখ্যা:
#   A-এর shape (n, m) আর B-এর shape (m, p) হলে A @ B-এর shape হয় (n, p)।
#   C[i][j] = A-এর i-তম row আর B-এর j-তম column-এর প্রতি জোড়ার গুণফলের যোগ।
#   ভেতরের দুটো dimension (m ও m) মিলতে হবে।

import torch

# ---------- Dot product (vector . vector) ----------
v1 = torch.tensor([1.0, 2.0, 3.0])
v2 = torch.tensor([4.0, 5.0, 6.0])
print('dot:', torch.dot(v1, v2))                       # 1*4 + 2*5 + 3*6 = 32

# ---------- Matrix x vector ----------
A = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])                     # (2, 3)
print('\nmv:', torch.mv(A, v1))                         # (2,)
                                                         # mv = matrix × vector

# ---------- Matrix x matrix ----------
B = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])                          # (3, 2)
print('\nA @ B:\n', A @ B)                              # (2, 2)
                                                         # (2,3) @ (3,2) → (2,2)
print('torch.mm    :\n', torch.mm(A, B))                # শুধু 2-D matrix-এর জন্য
print('torch.matmul:\n', torch.matmul(A, B))            # সবরকম shape-এর জন্য (সবচেয়ে সাধারণ)

# ---------- Element-wise vs matrix multiplication ----------
M = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
N = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
print('\nelement-wise M * N:\n', M * N)      # একই অবস্থানের গুণ
print('matrix       M @ N:\n', M @ N)      # আসল matrix গুণ (row × column)

# ---------- Manual implementation to understand the formula ----------
# বাংলা: সূত্রটা বোঝার জন্য তিনটা loop দিয়ে হাতে matrix গুণ লেখা হয়েছে (ধীর, শুধু শেখার জন্য)
def manual_matmul(X, Y):
    n, m = X.shape                 # X: n row, m column
    m2, p = Y.shape                # Y: m2 row, p column
    assert m == m2, 'Inner dimensions must match'     # ভেতরের dimension মিলানো যাচাই
    out = torch.zeros(n, p)        # ফলাফলের জন্য ফাঁকা (শূন্য) matrix
    for i in range(n):             # X-এর প্রতিটা row
        for j in range(p):         # Y-এর প্রতিটা column
            for k in range(m):     # প্রতি জোড়া গুণ করে যোগ
                out[i, j] += X[i, k] * Y[k, j]
    return out

print('\nmanual equals built-in:', torch.allclose(manual_matmul(A, B), A @ B))   # True হওয়া উচিত

# ---------- Batch matrix multiplication ----------
# বাংলা: ১০টা (3,4) matrix কে ১০টা (4,5) matrix-এর সাথে একসাথে জোড়ায় জোড়ায় গুণ
batch_a = torch.randn(10, 3, 4)
batch_b = torch.randn(10, 4, 5)
print('\nbmm shape   :', torch.bmm(batch_a, batch_b).shape)    # (10, 3, 5)
print('matmul shape:', (batch_a @ batch_b).shape)

# ---------- Linear layer is a matrix multiplication ----------
# বাংলা: Neural network-এর linear layer = x @ W + b
x = torch.randn(8, 10)           # 8 টা নমুনা, 10 টা feature
W = torch.randn(10, 4)           # weight: 10 input → 4 output
b = torch.randn(4)               # bias
print('\nlinear output:', (x @ W + b).shape)               # (8, 4)

# ---------- Shape error ----------
# বাংলা: (2,3) @ (2,3) — ভেতরের 3 আর 2 মেলে না, তাই error
try:
    torch.randn(2, 3) @ torch.randn(2, 3)
except RuntimeError as e:
    print('\nShape mismatch:', e)
