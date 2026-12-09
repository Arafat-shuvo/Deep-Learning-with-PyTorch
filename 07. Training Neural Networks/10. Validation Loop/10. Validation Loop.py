"""
10. Validation Loop

Concept:
    The validation loop measures performance on data the model is NOT trained on.
    - model.eval()   : turns off Dropout and uses BatchNorm running statistics
    - torch.no_grad(): no graph, less memory, faster
    - never call optimizer.step() here
    Use the validation loss to detect overfitting, stop early and pick the best model.
"""
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------- 1. train() vs eval() ----------
torch.manual_seed(0)
drop = nn.Dropout(p=0.5)
x = torch.ones(1, 10)
drop.train()
print('Dropout in train mode:', drop(x))                      # random zeros, survivors scaled to 2.0
drop.eval()
print('Dropout in eval mode :', drop(x))                      # unchanged

bn = nn.BatchNorm1d(3)
batch = torch.randn(16, 3) * 5 + 10
bn.train()
out_train = bn(batch)
bn.eval()
out_eval = bn(batch)
print('BatchNorm output differs between modes:', not torch.allclose(out_train, out_eval))


# ---------- 2. A reusable validation function ----------
@torch.no_grad()
def validate(model, loader, loss_fn):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    for xb, yb in loader:
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * xb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        count += xb.size(0)
    return total_loss / count, correct / count


# ---------- 3. Early stopping ----------
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float('inf')
        self.counter = 0
        self.best_state = None

    def step(self, val_loss, model):
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience                # True means stop


# ---------- 4. Small noisy dataset: the model will overfit ----------
torch.manual_seed(0)


def make(n):
    X = torch.randn(n, 2)
    y = ((X ** 2).sum(dim=1) > 1.5).long()
    flip = torch.rand(n) < 0.15                              # 15% label noise
    return X, torch.where(flip, 1 - y, y)


X_train, y_train = make(60)
X_val, y_val = make(500)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=20, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=250)

model = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
stopper = EarlyStopping(patience=15)

best_epoch = 0
print('\n{:>5} {:>11} {:>9} {:>10} {:>8}'.format('epoch', 'train loss', 'train acc', 'val loss', 'val acc'))
for epoch in range(1, 301):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss_fn(model(xb), yb).backward()
        optimizer.step()

    train_loss, train_acc = validate(model, train_loader, loss_fn)
    val_loss, val_acc = validate(model, val_loader, loss_fn)
    if val_loss < stopper.best:
        best_epoch = epoch
    if epoch == 1 or epoch % 20 == 0:
        print('{:>5} {:>11.4f} {:>9.3f} {:>10.4f} {:>8.3f}'.format(epoch, train_loss, train_acc, val_loss, val_acc))
    if stopper.step(val_loss, model):
        print('early stopping at epoch', epoch)
        break

model.load_state_dict(stopper.best_state)
val_loss, val_acc = validate(model, val_loader, loss_fn)
print('\nbest epoch {} | restored val loss {:.4f} | val accuracy {:.3f}'.format(best_epoch, val_loss, val_acc))
print('A growing gap between train and validation loss is the sign of overfitting.')

# ---------- 5. Validation loss can drive the learning rate ----------
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
for fake_val_loss in [1.0, 0.9, 0.9, 0.9, 0.9, 0.9]:
    scheduler.step(fake_val_loss)
print('lr after plateau:', optimizer.param_groups[0]['lr'])
