"""
Matrix Operations (NumPy)

Concept:
    Matrices are 2-D arrays. Neural networks are built from matrix operations:
    a linear layer computes  Y = X @ W.T + b.
"""
# বাংলা ব্যাখ্যা:
#   Matrix হলো 2-D অ্যারে। Neural network আসলে matrix অপারেশনের উপরেই দাঁড়িয়ে আছে।
#   একটা linear layer এই সূত্রে কাজ করে: Y = X @ W.T + b

import numpy as np

# দুটো ২x২ matrix, পুরো ফাইলে ব্যবহার হবে
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

# ---------- Addition, element-wise product, matrix product ----------
# বাংলা: * হলো element-wise গুণ, আর @ হলো আসল matrix গুণ (row × column)
print('A + B:\n', A + B)                         # প্রতিটা অবস্থানের যোগ
print('A * B (element-wise):\n', A * B)          # একই অবস্থানের element-এর গুণ
print('A @ B (matrix product):\n', A @ B)             # [[19, 22], [43, 50]]
                                                      # যেমন (0,0): 1*5 + 2*7 = 19
print('np.matmul equal:', np.array_equal(np.matmul(A, B), A @ B))   # np.matmul আর @ একই জিনিস
print('np.dot equal   :', np.array_equal(np.dot(A, B), A @ B))      # 2-D তে np.dot ও একই ফল দেয়

# ---------- Shape rule: (n, m) @ (m, p) -> (n, p) ----------
# বাংলা: প্রথম matrix-এর column সংখ্যা = দ্বিতীয়টার row সংখ্যা হতে হবে, নইলে গুণ সম্ভব নয়
X = np.ones((2, 3))
Y = np.ones((3, 4))
print('\n(2,3) @ (3,4) ->', (X @ Y).shape)       # ভেতরের 3 আর 3 মেলে, ফলাফল (2, 4)
try:
    X @ X                                        # (2,3) @ (2,3): ভেতরের 3 আর 2 মেলে না
except ValueError as err:
    print('(2,3) @ (2,3) fails:', err)

# ---------- Transpose ----------
# বাংলা: Transpose-এ row আর column জায়গা বদলায়
print('\nA.T:\n', A.T)
print('(A @ B).T == B.T @ A.T:', np.array_equal((A @ B).T, B.T @ A.T))   # গুণফলের transpose = উল্টো ক্রমে transpose-দের গুণ

# ---------- Identity, diagonal, triangular ----------
I = np.eye(2)                                    # Identity matrix: কর্ণে 1, বাকি 0
print('\nA @ I == A:', np.allclose(A @ I, A))      # identity দিয়ে গুণ করলে matrix বদলায় না
print('diag of A      :', np.diag(A))             # matrix থেকে কর্ণের মানগুলো বের করা: [1, 4]
print('diagonal matrix:\n', np.diag([1, 2, 3]))   # vector থেকে diagonal matrix বানানো
M = np.arange(1, 10).reshape(3, 3)               # 1 থেকে 9 দিয়ে ৩x৩ matrix
print('upper triangle:\n', np.triu(M))           # কর্ণের নিচের অংশ 0 করে দেয়
print('lower triangle:\n', np.tril(M))           # কর্ণের উপরের অংশ 0 করে দেয়

# ---------- Determinant, trace, rank ----------
print('\ndeterminant:', round(np.linalg.det(A), 4))              # 1*4 - 2*3 = -2
                                                               # Determinant 0 হলে matrix-এর inverse থাকে না
print('trace      :', np.trace(A))                            # 1 + 4 = 5
                                                               # Trace = কর্ণের মানগুলোর যোগফল
print('rank       :', np.linalg.matrix_rank(A))                # rank = স্বাধীন row/column-এর সংখ্যা

# ---------- Inverse ----------
# বাংলা: A @ A_inv = Identity হয়। Inverse শুধু non-singular matrix-এর থাকে
A_inv = np.linalg.inv(A)
print('\ninverse:\n', A_inv)
print('A @ inverse is identity:', np.allclose(A @ A_inv, np.eye(2)))

singular = np.array([[1.0, 2.0],
                     [2.0, 4.0]])                               # second row = 2 * first row
                                                                # দ্বিতীয় row প্রথমটার দ্বিগুণ, তাই এটা singular (determinant = 0)
print('singular determinant:', round(np.linalg.det(singular), 4))
try:
    np.linalg.inv(singular)                                     # singular matrix-এর inverse নেই, তাই error আসবে
except np.linalg.LinAlgError as err:
    print('inverse of singular matrix fails:', err)

# ---------- Matrix power and outer product ----------
print('\nA^3:\n', np.linalg.matrix_power(A, 3))     # A @ A @ A (matrix-এর ঘাত)
print('outer product:\n', np.outer([1, 2, 3], [4, 5]))   # outer product: ৩টা × ২টা = (3, 2) matrix, প্রতিটা জোড়ার গুণ

# ---------- Batch matrix multiplication ----------
# বাংলা: ৫টা (2,3) matrix কে ৫টা (3,4) matrix-এর সাথে একসাথে জোড়ায় জোড়ায় গুণ
batch_a = np.random.default_rng(0).normal(size=(5, 2, 3))
batch_b = np.random.default_rng(1).normal(size=(5, 3, 4))
print('\nbatch matmul shape:', (batch_a @ batch_b).shape)       # (5, 2, 4)
                                                                 # প্রথম dimension (batch) একই থাকে, শেষ দুটোতে matrix গুণ হয়

# ---------- einsum: the same operations in index notation ----------
# বাংলা: einsum index-সংকেত দিয়ে যেকোনো টেনসর অপারেশন লেখার সংক্ষিপ্ত উপায়
print('\neinsum matmul equal:', np.array_equal(np.einsum('ij,jk->ik', A, B), A @ B))   # 'ij,jk->ik' = matrix গুণ
print('einsum trace      :', np.einsum('ii->', A))                                      # 'ii->' = কর্ণের যোগফল (trace)
print('einsum row sums   :', np.einsum('ij->i', A))                                     # 'ij->i' = প্রতিটা row-এর যোগফল

# ---------- A linear layer as a matrix operation ----------
# বাংলা: Neural network-এর একটা linear layer ঠিক এভাবেই কাজ করে
rng = np.random.default_rng(0)
batch = rng.normal(size=(4, 3))             # 4 samples, 3 features
W = rng.normal(size=(2, 3))                 # 2 neurons, 3 inputs each
bias = np.array([0.1, -0.1])                # প্রতিটা neuron-এর জন্য একটা bias
out = batch @ W.T + bias                    # (4,3) @ (3,2) = (4,2), তারপর bias broadcasting-এ যোগ হয়
print('\nlinear layer output shape:', out.shape)             # (4, 2)
