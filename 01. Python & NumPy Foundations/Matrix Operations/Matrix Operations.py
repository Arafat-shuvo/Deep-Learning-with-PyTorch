"""
Matrix Operations (NumPy)

Concept:
    Matrices are 2-D arrays. Neural networks are built from matrix operations:
    a linear layer computes  Y = X @ W.T + b.
"""
import numpy as np

A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

# ---------- Addition, element-wise product, matrix product ----------
print('A + B:\n', A + B)
print('A * B (element-wise):\n', A * B)
print('A @ B (matrix product):\n', A @ B)             # [[19, 22], [43, 50]]
print('np.matmul equal:', np.array_equal(np.matmul(A, B), A @ B))
print('np.dot equal   :', np.array_equal(np.dot(A, B), A @ B))

# ---------- Shape rule: (n, m) @ (m, p) -> (n, p) ----------
X = np.ones((2, 3))
Y = np.ones((3, 4))
print('\n(2,3) @ (3,4) ->', (X @ Y).shape)
try:
    X @ X
except ValueError as err:
    print('(2,3) @ (2,3) fails:', err)

# ---------- Transpose ----------
print('\nA.T:\n', A.T)
print('(A @ B).T == B.T @ A.T:', np.array_equal((A @ B).T, B.T @ A.T))

# ---------- Identity, diagonal, triangular ----------
I = np.eye(2)
print('\nA @ I == A:', np.allclose(A @ I, A))
print('diag of A      :', np.diag(A))
print('diagonal matrix:\n', np.diag([1, 2, 3]))
M = np.arange(1, 10).reshape(3, 3)
print('upper triangle:\n', np.triu(M))
print('lower triangle:\n', np.tril(M))

# ---------- Determinant, trace, rank ----------
print('\ndeterminant:', round(np.linalg.det(A), 4))              # 1*4 - 2*3 = -2
print('trace      :', np.trace(A))                            # 1 + 4 = 5
print('rank       :', np.linalg.matrix_rank(A))

# ---------- Inverse ----------
A_inv = np.linalg.inv(A)
print('\ninverse:\n', A_inv)
print('A @ inverse is identity:', np.allclose(A @ A_inv, np.eye(2)))

singular = np.array([[1.0, 2.0],
                     [2.0, 4.0]])                               # second row = 2 * first row
print('singular determinant:', round(np.linalg.det(singular), 4))
try:
    np.linalg.inv(singular)
except np.linalg.LinAlgError as err:
    print('inverse of singular matrix fails:', err)

# ---------- Matrix power and outer product ----------
print('\nA^3:\n', np.linalg.matrix_power(A, 3))
print('outer product:\n', np.outer([1, 2, 3], [4, 5]))

# ---------- Batch matrix multiplication ----------
batch_a = np.random.default_rng(0).normal(size=(5, 2, 3))
batch_b = np.random.default_rng(1).normal(size=(5, 3, 4))
print('\nbatch matmul shape:', (batch_a @ batch_b).shape)       # (5, 2, 4)

# ---------- einsum: the same operations in index notation ----------
print('\neinsum matmul equal:', np.array_equal(np.einsum('ij,jk->ik', A, B), A @ B))
print('einsum trace      :', np.einsum('ii->', A))
print('einsum row sums   :', np.einsum('ij->i', A))

# ---------- A linear layer as a matrix operation ----------
rng = np.random.default_rng(0)
batch = rng.normal(size=(4, 3))             # 4 samples, 3 features
W = rng.normal(size=(2, 3))                 # 2 neurons, 3 inputs each
bias = np.array([0.1, -0.1])
out = batch @ W.T + bias
print('\nlinear layer output shape:', out.shape)             # (4, 2)
