"""
Broadcasting (NumPy)

Concept:
    Broadcasting lets NumPy combine arrays of different shapes without copying data.

Rules (compare shapes from the last dimension backwards):
    1. Two dimensions are compatible if they are equal or one of them is 1.
    2. Missing dimensions on the left count as 1.
    3. The result has the larger size in each dimension.
"""
import numpy as np

# ---------- Scalar ----------
a = np.array([1, 2, 3])
print('array + scalar:', a + 10)

# ---------- (2, 3) + (3,) ----------
m = np.array([[1, 2, 3],
              [4, 5, 6]])
row = np.array([10, 20, 30])
print('\n(2,3) + (3,):\n', m + row)                       # row added to every row

# ---------- (2, 3) + (2, 1) ----------
col = np.array([[100], [200]])
print('\n(2,3) + (2,1):\n', m + col)                      # column added to every column

# ---------- (3, 1) + (1, 4) -> (3, 4) ----------
x = np.array([[1], [2], [3]])
y = np.array([[10, 20, 30, 40]])
print('\n(3,1) + (1,4):\n', x + y)

# ---------- np.newaxis to line up dimensions ----------
v = np.array([1, 2, 3])
w = np.array([10, 20])
print('\nouter sum with newaxis:\n', v[:, np.newaxis] + w[np.newaxis, :])   # (3,1) + (1,2)

# ---------- Seeing the broadcast shapes ----------
print('\nbroadcast shape:', np.broadcast(x, y).shape)
bx, by = np.broadcast_arrays(x, y)
print('broadcast_arrays shapes:', bx.shape, by.shape)
print('broadcast_to (no copy):\n', np.broadcast_to(np.array([1, 2, 3]), (2, 3)))

# ---------- Incompatible shapes ----------
try:
    np.ones((2, 3)) + np.ones(2)
except ValueError as err:
    print('\nCannot broadcast (2,3) with (2,):', err)

# ---------- Practical use 1: normalize each column ----------
data = np.array([[1.0, 200.0],
                 [2.0, 400.0],
                 [3.0, 600.0]])
normalized = (data - data.mean(axis=0)) / data.std(axis=0)   # (3,2) with (2,)
print('\nnormalized columns:\n', np.round(normalized, 3))
print('column means:', np.round(normalized.mean(axis=0), 6))

# ---------- Practical use 2: image channel normalization ----------
rng = np.random.default_rng(0)
img = rng.integers(0, 256, size=(4, 4, 3)).astype(float)      # H, W, C
ch_mean = img.mean(axis=(0, 1))                               # shape (3,)
ch_std = img.std(axis=(0, 1))
img_norm = (img - ch_mean) / ch_std                           # (4,4,3) with (3,)
print('\nchannel means after normalization:', np.round(img_norm.mean(axis=(0, 1)), 6))

# ---------- Practical use 3: pairwise distances without loops ----------
P = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 3.0]])   # (4, 2)
Q = np.array([[0.0, 1.0], [2.0, 2.0], [4.0, 0.0]])               # (3, 2)
diff = P[:, np.newaxis, :] - Q[np.newaxis, :, :]                 # (4, 1, 2) - (1, 3, 2) -> (4, 3, 2)
dist = np.sqrt((diff ** 2).sum(axis=-1))                         # (4, 3)
print('\ndistance matrix shape:', dist.shape)
print(np.round(dist, 3))
print('check one pair:', np.linalg.norm(P[1] - Q[2]).round(3), '==', dist[1, 2].round(3))

# ---------- Accidental broadcasting bug ----------
pred = np.zeros((5, 1))
target = np.zeros(5)
print('\n(5,1) - (5,) gives shape', (pred - target).shape, '<- (5,5), probably a bug')
