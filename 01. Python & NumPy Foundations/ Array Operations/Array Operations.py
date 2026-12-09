"""
Array Operations (NumPy)

Concept:
    NumPy applies operations to whole arrays at once (vectorization), which is much
    faster than Python loops. PyTorch tensors follow almost the same rules.
"""
import numpy as np

a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

# ---------- Element-wise arithmetic ----------
print('a + b :', a + b)
print('a * b :', a * b)                      # element-wise, not matrix multiplication
print('b / a :', b / a)
print('a ** 2:', a ** 2)
print('a + 5 :', a + 5)

# ---------- Universal functions ----------
x = np.array([1.0, 4.0, 9.0])
print('\nsqrt:', np.sqrt(x))
print('exp :', np.exp(np.array([0.0, 1.0])))
print('log :', np.log(x))
print('abs :', np.abs(np.array([-1, 2, -3])))

# ---------- Aggregations ----------
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print('\nsum all   :', m.sum())
print('sum axis=0:', m.sum(axis=0), '(per column)')
print('sum axis=1:', m.sum(axis=1), '(per row)')
print('mean      :', m.mean())
print('std       :', round(m.std(), 4))
print('max / min :', m.max(), m.min())
print('argmax    :', m.argmax(), '| argmax axis=1:', m.argmax(axis=1))
print('keepdims  :', m.sum(axis=1, keepdims=True).shape)
print('cumsum    :', np.cumsum(a))

# ---------- Comparison and boolean masks ----------
vals = np.array([5, -2, 7, -9, 0])
mask = vals > 0
print('\nmask      :', mask)
print('vals[mask]:', vals[mask])
print('count > 0 :', mask.sum())
print('any / all :', (vals > 0).any(), (vals > -10).all())
print('where     :', np.where(vals > 0, vals, 0))
print('clip      :', np.clip(vals, -1, 5))

# ---------- Sorting and unique ----------
r = np.array([3, 1, 2, 3, 1])
print('\nsort   :', np.sort(r))
print('argsort:', np.argsort(r))
print('unique :', np.unique(r))
values, counts = np.unique(r, return_counts=True)
print('counts :', dict(zip(values.tolist(), counts.tolist())))

# ---------- Joining and splitting ----------
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print('\nvstack:\n', np.vstack([A, B]))
print('hstack:\n', np.hstack([A, B]))
print('stack axis=0 shape:', np.stack([A, B], axis=0).shape)
print('split:', np.split(np.arange(6), 3))

# ---------- Reshaping ----------
z = np.arange(12)
print('\nreshape (3, 4):\n', z.reshape(3, 4))
print('reshape (-1, 6):', z.reshape(-1, 6).shape)
print('flatten:', z.reshape(3, 4).flatten().shape)
print('transpose shape:', z.reshape(3, 4).T.shape)

# ---------- Copy vs view ----------
orig = np.array([1, 2, 3])
view = orig[:2]
view[0] = 99
print('\nslice is a view, original changed:', orig)
copy = orig.copy()
copy[0] = -1
print('copy does not change the original:', orig)

# ---------- Vectorized vs loop ----------
data = np.arange(1_000_000)
loop_total = 0
for v in data[:1000]:
    loop_total += v * 2
print('\nloop over 1000 items:', loop_total, '| vectorized over 1,000,000:', (data * 2).sum())
