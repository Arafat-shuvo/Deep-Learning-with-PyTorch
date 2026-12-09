"""
01. Dataset Preparation

Concept:
    Before training we must:
    1. load the data into tensors with the right dtype (features float32, class labels long)
    2. split it into train / validation / test sets
    3. normalize the features using ONLY training statistics (no data leakage)
    4. check shapes and class balance
"""
import torch
import torch.nn.functional as F

# ---------- 1. Create a synthetic dataset (features on different scales) ----------
g = torch.Generator().manual_seed(0)
N = 1000
raw = torch.randn(N, 2, generator=g)
labels = ((raw ** 2).sum(dim=1) > 1.5).long()                        # class 1 outside a circle
X = raw * torch.tensor([2.0, 5.0]) + torch.tensor([10.0, -3.0])       # shift and scale the features

print('X shape:', tuple(X.shape), '| dtype:', X.dtype)
print('y shape:', tuple(labels.shape), '| dtype:', labels.dtype)
print('feature means:', X.mean(dim=0).tolist())
print('feature stds :', X.std(dim=0).tolist())

# ---------- 2. Random train / validation / test split (70 / 15 / 15) ----------
perm = torch.randperm(N, generator=g)
n_train, n_val = int(0.70 * N), int(0.15 * N)
train_idx = perm[:n_train]
val_idx = perm[n_train:n_train + n_val]
test_idx = perm[n_train + n_val:]
print('\nsizes -> train {}, val {}, test {}'.format(len(train_idx), len(val_idx), len(test_idx)))

X_train, y_train = X[train_idx], labels[train_idx]
X_val, y_val = X[val_idx], labels[val_idx]
X_test, y_test = X[test_idx], labels[test_idx]

# ---------- 3. Normalize with TRAINING statistics only ----------
mean = X_train.mean(dim=0)
std = X_train.std(dim=0)

X_train_n = (X_train - mean) / std
X_val_n = (X_val - mean) / std            # same mean and std, never recomputed on val/test
X_test_n = (X_test - mean) / std

print('\nafter normalization (train): mean', [round(v, 3) for v in X_train_n.mean(dim=0).tolist()],
      '| std', [round(v, 3) for v in X_train_n.std(dim=0).tolist()])
print('val mean is close to, but not exactly, 0:', [round(v, 3) for v in X_val_n.mean(dim=0).tolist()])

# ---------- 4. Class balance ----------
print('\nclass counts train:', torch.bincount(y_train).tolist())
print('class counts val  :', torch.bincount(y_val).tolist())


# ---------- 5. Stratified split keeps class proportions in every part ----------
def stratified_split(y, fractions, generator):
    parts = [[] for _ in fractions]
    for c in y.unique():
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx), generator=generator)]
        start = 0
        for k, frac in enumerate(fractions):
            end = start + int(round(frac * len(idx))) if k < len(fractions) - 1 else len(idx)
            parts[k].append(idx[start:end])
            start = end
    return [torch.cat(p) for p in parts]


tr, va, te = stratified_split(labels, [0.7, 0.15, 0.15], g)
for name, part in [('train', tr), ('val', va), ('test', te)]:
    counts = torch.bincount(labels[part])
    print('stratified {:<5}: size {} | class 1 share {:.3f}'.format(name, len(part), (counts[1] / counts.sum()).item()))

# ---------- 6. Label formats ----------
print('\nclass indices (for CrossEntropyLoss):', y_train[:5].tolist())
print('one-hot:\n', F.one_hot(y_train[:3], num_classes=2))
print('float labels (for BCEWithLogitsLoss):', y_train[:5].float().tolist())

# ---------- 7. Sanity checks before training ----------
assert X_train_n.dtype == torch.float32 and y_train.dtype == torch.long
assert X_train_n.shape[0] == y_train.shape[0]
assert not torch.isnan(X_train_n).any()
print('\nall checks passed')
