"""
06. Loss Calculation

Concept:
    The loss is one number that measures how wrong the predictions are.
    - classification: CrossEntropyLoss(logits, class_indices)
    - regression    : MSELoss(predictions, targets)
    A new model on a balanced 2-class problem should start near ln(2) = 0.693.
    Always use loss.item() when logging, so the graph is not kept alive.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(1000, 2)
y = ((X ** 2).sum(dim=1) > 1.5).long()

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
loss_fn = nn.CrossEntropyLoss()

# ---------- 1. Loss of one batch ----------
logits = model(X[:64])
loss = loss_fn(logits, y[:64])
print('loss at initialization: {:.4f} | ln(2) = {:.4f}'.format(loss.item(), math.log(2)))
print('loss is a scalar tensor:', loss.shape, '| has grad_fn:', loss.grad_fn is not None)

# ---------- 2. Per-sample losses ----------
per_sample = F.cross_entropy(logits, y[:64], reduction='none')
print('\nper-sample shape:', tuple(per_sample.shape))
print('mean of per-sample equals the loss:', torch.allclose(per_sample.mean(), loss))
print('hardest sample loss: {:.4f}'.format(per_sample.max().item()))

# ---------- 3. Averaging the loss over an epoch correctly ----------
loader = DataLoader(TensorDataset(X, y), batch_size=64)       # 1000 = 15 x 64 + 40
model.eval()
with torch.no_grad():
    full_loss = loss_fn(model(X), y).item()

    naive_sum, weighted_sum, count, batches = 0.0, 0.0, 0, 0
    for xb, yb in loader:
        batch_loss = loss_fn(model(xb), yb).item()
        naive_sum += batch_loss
        weighted_sum += batch_loss * xb.size(0)
        count += xb.size(0)
        batches += 1

print('\nloss on the whole dataset      : {:.6f}'.format(full_loss))
print('weighted average (correct)    : {:.6f}'.format(weighted_sum / count))
print('plain average of batch means  : {:.6f}  <- slightly off, last batch is smaller'.format(naive_sum / batches))

# ---------- 4. Do not accumulate the loss tensor ----------
model.train()
running_tensor, running_float = 0, 0.0
for xb, yb in loader:
    loss = loss_fn(model(xb), yb)
    running_tensor = running_tensor + loss                     # keeps every graph in memory
    running_float += loss.item()                               # plain Python number
print('\naccumulated tensor still has a graph:', running_tensor.requires_grad)
print('accumulated float is just a number :', type(running_float).__name__)

# ---------- 5. Class weights for imbalanced data ----------
weights = torch.tensor([1.0, 3.0])
weighted_loss = nn.CrossEntropyLoss(weight=weights)
print('\nunweighted: {:.4f} | class-1 weighted: {:.4f}'.format(
    loss_fn(logits, y[:64]).item(), weighted_loss(logits, y[:64]).item()))

# ---------- 6. Regression loss ----------
pred = torch.tensor([2.5, 0.0, 2.0])
target = torch.tensor([3.0, -0.5, 2.0])
print('\nMSE:', nn.MSELoss()(pred, target).item(), '| MAE:', nn.L1Loss()(pred, target).item())

# ---------- 7. Sanity check: the model can overfit one batch ----------
xb, yb = X[:16], y[:16]
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for step in range(200):
    opt.zero_grad()
    loss = loss_fn(model(xb), yb)
    loss.backward()
    opt.step()
print('loss after overfitting one batch: {:.4f} (should be close to 0)'.format(loss.item()))
