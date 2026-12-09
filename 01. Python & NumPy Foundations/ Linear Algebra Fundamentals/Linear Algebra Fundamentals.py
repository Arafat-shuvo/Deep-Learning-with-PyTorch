"""
Linear Algebra Fundamentals (NumPy)

Concept:
    Vectors, norms, dot products, solving linear systems, eigenvalues, SVD and
    least squares are the math behind linear regression, PCA and neural networks.
"""
import numpy as np

# ---------- Vectors and norms ----------
a = np.array([3.0, 4.0])
b = np.array([1.0, 2.0])
print('L2 norm  :', np.linalg.norm(a))                         # 5.0
print('L1 norm  :', np.linalg.norm(a, 1))                      # 7.0
print('Linf norm:', np.linalg.norm(a, np.inf))                 # 4.0
print('unit vector:', a / np.linalg.norm(a))

# ---------- Dot product, angle, cosine similarity ----------
print('\ndot product:', a @ b)                                    # 3*1 + 4*2 = 11
cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
print('cosine similarity:', round(cos, 4))
print('angle (degrees)  :', round(float(np.degrees(np.arccos(cos))), 2))
print('orthogonal vectors dot:', np.array([1, 0]) @ np.array([0, 1]))

# Projection of b onto a
proj = (a @ b) / (a @ a) * a
print('projection of b onto a:', proj)

# ---------- Matrix times vector ----------
A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
x = np.array([1.0, 2.0])
print('\nA @ x =', A @ x)                                      # [4, 7]

# ---------- Solving Ax = rhs ----------
rhs = np.array([5.0, 10.0])
solution = np.linalg.solve(A, rhs)                             # 2x + y = 5, x + 3y = 10
print('solution:', solution, '| check A @ solution:', A @ solution)
print('determinant:', round(np.linalg.det(A), 4), '| rank:', np.linalg.matrix_rank(A))

# ---------- Eigenvalues and eigenvectors ----------
S = np.array([[2.0, 1.0],
              [1.0, 2.0]])
vals, vecs = np.linalg.eigh(S)                                 # eigh for symmetric matrices
print('\neigenvalues:', vals)                                    # [1, 3]
for i in range(2):
    v = vecs[:, i]
    print('S @ v == lambda * v for eigenvalue {:.0f}:'.format(vals[i]), np.allclose(S @ v, vals[i] * v))

# ---------- Singular value decomposition ----------
M = np.array([[3.0, 1.0, 1.0],
              [-1.0, 3.0, 1.0]])
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print('\nsingular values:', np.round(s, 4))
print('U, S, Vt shapes:', U.shape, s.shape, Vt.shape)
print('reconstruction U @ diag(s) @ Vt equals M:', np.allclose(U @ np.diag(s) @ Vt, M))

# ---------- Least squares (linear regression) ----------
rng = np.random.default_rng(0)
x_data = rng.uniform(-3, 3, size=50)
y_data = 2 * x_data + 1 + 0.1 * rng.normal(size=50)
X = np.column_stack([x_data, np.ones(50)])                    # design matrix with a bias column

weights, *_ = np.linalg.lstsq(X, y_data, rcond=None)
normal_eq = np.linalg.inv(X.T @ X) @ X.T @ y_data              # (X^T X)^-1 X^T y
print('\nlstsq slope, intercept        :', np.round(weights, 3), '(true: 2, 1)')
print('normal equation slope, intercept:', np.round(normal_eq, 3))

# ---------- PCA with eigenvectors of the covariance matrix ----------
data = rng.normal(size=(200, 2)) @ np.array([[2.0, 1.0],
                                              [0.0, 0.5]])
centered = data - data.mean(axis=0)
cov = np.cov(centered.T)
eig_vals, eig_vecs = np.linalg.eigh(cov)                       # ascending order
explained = eig_vals[::-1] / eig_vals.sum()
print('\nexplained variance ratio:', np.round(explained, 3))
projected = centered @ eig_vecs[:, -1]                        # project on the first component
print('projected data shape:', projected.shape)
