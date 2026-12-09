"""
03. TensorDataset

Concept:
    TensorDataset wraps one or more tensors that have the same first dimension.
    dataset[i] returns a tuple with the i-th row of every tensor.
    It is the quickest way to feed in-memory tensors to a DataLoader.
"""
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset, random_split

features = torch.randn(10, 3)
labels = torch.arange(10)
dataset = TensorDataset(features, labels)

# ---------- Basic use ----------
print('length:', len(dataset))
x0, y0 = dataset[0]                                         # tuple unpacking
print('sample 0 -> x shape {} | label {}'.format(tuple(x0.shape), y0.item()))

xs, ys = dataset[2:5]                                       # slicing returns tensors
print('slice [2:5] -> x shape {} | labels {}'.format(tuple(xs.shape), ys.tolist()))
print('tensors stored:', len(dataset.tensors))

# ---------- More than two tensors ----------
weights = torch.rand(10)
multi = TensorDataset(features, labels, weights)
x, y, w = multi[3]
print('\nthree tensors per sample:', tuple(x.shape), y.item(), round(w.item(), 3))

# ---------- First dimensions must match ----------
try:
    TensorDataset(torch.randn(10, 3), torch.arange(9))
except Exception as err:
    print('\nmismatched sizes ->', type(err).__name__, ':', err)

# ---------- Splitting ----------
gen = torch.Generator().manual_seed(0)
train_set, val_set = random_split(dataset, [7, 3], generator=gen)
print('\nrandom_split sizes:', len(train_set), len(val_set))
print('train indices:', train_set.indices)

first_half = Subset(dataset, list(range(5)))
print('Subset size:', len(first_half))

# ---------- Joining datasets ----------
extra = TensorDataset(torch.randn(4, 3), torch.arange(100, 104))
combined = ConcatDataset([dataset, extra])
print('\nConcatDataset size:', len(combined), '| last label:', combined[13][1].item())

# ---------- With a DataLoader ----------
loader = DataLoader(train_set, batch_size=3, shuffle=True)
for xb, yb in loader:
    print('batch x', tuple(xb.shape), 'labels', yb.tolist())

# ---------- Building from numpy arrays ----------
import numpy as np

arr_x = np.random.rand(6, 2).astype('float32')
arr_y = np.array([0, 1, 0, 1, 1, 0])
ds = TensorDataset(torch.from_numpy(arr_x), torch.from_numpy(arr_y))
print('\nfrom numpy:', len(ds), ds[0][0].dtype, ds[0][1].dtype)
