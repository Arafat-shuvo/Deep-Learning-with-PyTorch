"""
Linear Algebra Fundamentals (NumPy)

Concept:
    Vectors, norms, dot products, solving linear systems, eigenvalues, SVD and
    least squares are the math behind linear regression, PCA and neural networks.
"""
# বাংলা ব্যাখ্যা:
#   Linear Algebra (রৈখিক বীজগণিত) হলো মেশিন লার্নিংয়ের গাণিতিক ভিত্তি।
#   Vector, norm, dot product, সমীকরণ সমাধান, eigenvalue, SVD আর least squares
#   এগুলোই linear regression, PCA এবং neural network-এর পেছনের গণিত।

import numpy as np

# ---------- Vectors and norms ----------
# বাংলা: Norm হলো একটা vector-এর 'দৈর্ঘ্য' মাপার উপায়
a = np.array([3.0, 4.0])
b = np.array([1.0, 2.0])
print('L2 norm  :', np.linalg.norm(a))                         # 5.0
                                                               # L2 norm = √(3² + 4²) = 5 (সাধারণ জ্যামিতিক দৈর্ঘ্য)
print('L1 norm  :', np.linalg.norm(a, 1))                      # 7.0
                                                               # L1 norm = |3| + |4| = 7 (পরম মানের যোগফল)
print('Linf norm:', np.linalg.norm(a, np.inf))                 # 4.0
                                                               # L∞ norm = সবচেয়ে বড় পরম মান = 4
print('unit vector:', a / np.linalg.norm(a))                   # দৈর্ঘ্য দিয়ে ভাগ করলে unit vector (দৈর্ঘ্য ১) পাই

# ---------- Dot product, angle, cosine similarity ----------
# বাংলা: Dot product দিয়ে দুই vector কতটা একই দিকে আছে তা বোঝা যায়
print('\ndot product:', a @ b)                                    # 3*1 + 4*2 = 11
cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))        # cosine similarity = dot product / (দৈর্ঘ্যের গুণফল)
print('cosine similarity:', round(cos, 4))                      # ১ হলে একই দিক, ০ হলে লম্ব, -১ হলে বিপরীত দিক
print('angle (degrees)  :', round(float(np.degrees(np.arccos(cos))), 2))   # arccos দিয়ে কোণ (radian) বের করে degree-তে রূপান্তর
print('orthogonal vectors dot:', np.array([1, 0]) @ np.array([0, 1]))      # লম্ব (orthogonal) vector-এর dot product সবসময় 0

# Projection of b onto a
# বাংলা: b vector-কে a-এর দিকে 'ছায়া' ফেললে যে vector পাই সেটাই projection
proj = (a @ b) / (a @ a) * a
print('projection of b onto a:', proj)

# ---------- Matrix times vector ----------
# বাংলা: Matrix × vector = একটা নতুন vector (matrix vector-কে রূপান্তর করে)
A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
x = np.array([1.0, 2.0])
print('\nA @ x =', A @ x)                                      # [4, 7]
                                                               # প্রথম: 2*1 + 1*2 = 4, দ্বিতীয়: 1*1 + 3*2 = 7

# ---------- Solving Ax = rhs ----------
# বাংলা: দুই চলকের সমীকরণ জোট সমাধান করা
rhs = np.array([5.0, 10.0])
solution = np.linalg.solve(A, rhs)                             # 2x + y = 5, x + 3y = 10
print('solution:', solution, '| check A @ solution:', A @ solution)   # যাচাই: A @ solution আবার rhs-এর সমান হওয়া উচিত
print('determinant:', round(np.linalg.det(A), 4), '| rank:', np.linalg.matrix_rank(A))   # det ≠ 0 এবং rank পূর্ণ মানে সমাধান আছে

# ---------- Eigenvalues and eigenvectors ----------
# বাংলা: Eigenvector হলো এমন vector যাকে matrix দিয়ে গুণ করলে শুধু দৈর্ঘ্য বদলায়, দিক বদলায় না।
#        দৈর্ঘ্য যত গুণ বদলায় সেটাই eigenvalue (λ)। সম্পর্ক: S @ v = λ * v
S = np.array([[2.0, 1.0],
              [1.0, 2.0]])
vals, vecs = np.linalg.eigh(S)                                 # eigh for symmetric matrices
                                                               # eigh শুধু symmetric matrix-এর জন্য, দ্রুত ও নির্ভরযোগ্য
print('\neigenvalues:', vals)                                    # [1, 3]
for i in range(2):
    v = vecs[:, i]                                             # i-তম column হলো i-তম eigenvector
    print('S @ v == lambda * v for eigenvalue {:.0f}:'.format(vals[i]), np.allclose(S @ v, vals[i] * v))   # সম্পর্কটা ঠিক কিনা যাচাই

# ---------- Singular value decomposition ----------
# বাংলা: SVD যেকোনো matrix-কে তিনটা matrix-এর গুণফলে ভাঙে: M = U · diag(s) · Vt
M = np.array([[3.0, 1.0, 1.0],
              [-1.0, 3.0, 1.0]])
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print('\nsingular values:', np.round(s, 4))                      # singular value গুলো বড় থেকে ছোট ক্রমে থাকে
print('U, S, Vt shapes:', U.shape, s.shape, Vt.shape)
print('reconstruction U @ diag(s) @ Vt equals M:', np.allclose(U @ np.diag(s) @ Vt, M))   # তিনটা জুড়ে মূল M ফেরত আসে কিনা

# ---------- Least squares (linear regression) ----------
# বাংলা: Least squares দিয়ে ডাটার সবচেয়ে ভালো সরলরেখা (y = wx + b) খুঁজে বের করা হয়
rng = np.random.default_rng(0)                                 # seed 0 দেওয়ায় প্রতিবার একই random সংখ্যা পাব
x_data = rng.uniform(-3, 3, size=50)                           # -3 থেকে 3 এর মধ্যে ৫০টা random x
y_data = 2 * x_data + 1 + 0.1 * rng.normal(size=50)            # আসল সম্পর্ক y = 2x + 1, সাথে সামান্য noise
X = np.column_stack([x_data, np.ones(50)])                    # design matrix with a bias column
                                                               # দ্বিতীয় column-এ সব 1, এটা bias (intercept) শেখার জন্য

weights, *_ = np.linalg.lstsq(X, y_data, rcond=None)           # lstsq সরাসরি সেরা weight বের করে
normal_eq = np.linalg.inv(X.T @ X) @ X.T @ y_data              # (X^T X)^-1 X^T y
                                                               # Normal equation: একই ফলাফল গাণিতিক সূত্র দিয়ে
print('\nlstsq slope, intercept        :', np.round(weights, 3), '(true: 2, 1)')   # আসল মান 2 আর 1 এর কাছাকাছি আসা উচিত
print('normal equation slope, intercept:', np.round(normal_eq, 3))

# ---------- PCA with eigenvectors of the covariance matrix ----------
# বাংলা: PCA ডাটার সবচেয়ে বেশি বিস্তারের দিক (principal component) খুঁজে বের করে,
#        covariance matrix-এর eigenvector দিয়ে
data = rng.normal(size=(200, 2)) @ np.array([[2.0, 1.0],
                                              [0.0, 0.5]])   # ২০০টা বিন্দুকে একটা matrix দিয়ে গুণ করে ডাটাকে বাঁকানো/টানা হলো
centered = data - data.mean(axis=0)                            # প্রতিটা feature থেকে গড় বিয়োগ করে কেন্দ্রে আনা (PCA-র আগে জরুরি)
cov = np.cov(centered.T)                                       # covariance matrix (২x২)
eig_vals, eig_vecs = np.linalg.eigh(cov)                       # ascending order
                                                               # eigenvalue ছোট থেকে বড় ক্রমে আসে
explained = eig_vals[::-1] / eig_vals.sum()                    # উল্টে বড়টা আগে, তারপর মোটের অনুপাতে ভাগ = explained variance ratio
print('\nexplained variance ratio:', np.round(explained, 3))    # প্রতিটা component মোট variance-এর কত অংশ ধরে রাখে
projected = centered @ eig_vecs[:, -1]                        # project on the first component
                                                               # সবচেয়ে বড় eigenvalue-র eigenvector-এ ডাটা প্রজেক্ট করে ২-D থেকে ১-D করা
print('projected data shape:', projected.shape)
