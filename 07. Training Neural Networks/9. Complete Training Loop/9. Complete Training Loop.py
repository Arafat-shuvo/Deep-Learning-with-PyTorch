"""
09. Complete Training Loop

A full, runnable pipeline:
    data -> split -> DataLoaders -> model -> loss -> optimizer
    for each epoch: train over batches, then validate
    keep the best model by validation loss
"""
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)

# ---------- 1. Data ----------
X = torch.randn(2000, 2)
y = ((X ** 2).sum(dim=1) > 1.5).long()
dataset = TensorDataset(X, y)
train_set, val_set = random_split(dataset, [1600, 400], generator=torch.Generator().manual_seed(0))
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False)

# ---------- 2. Model, loss, optimizer ----------
model = nn.Sequential(
    nn.Linear(2, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 2),
).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


# ---------- 3. One pass over a loader ----------
def run_epoch(loader, train):
    model.train(train)                                       # train mode or eval mode
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(train):                      # gradients only when training
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            count += xb.size(0)
    return total_loss / count, correct / count


# ---------- 4. Training loop with best-model tracking ----------
epochs = 30
best_val_loss, best_state, best_epoch = float('inf'), None, 0
history = []

print('\n{:>5} {:>11} {:>10} {:>10} {:>9}'.format('epoch', 'train loss', 'train acc', 'val loss', 'val acc'))
for epoch in range(1, epochs + 1):
    train_loss, train_acc = run_epoch(train_loader, train=True)
    val_loss, val_acc = run_epoch(val_loader, train=False)
    history.append((train_loss, val_loss))

    if val_loss < best_val_loss:
        best_val_loss, best_epoch = val_loss, epoch
        best_state = copy.deepcopy(model.state_dict())

    if epoch == 1 or epoch % 5 == 0:
        print('{:>5} {:>11.4f} {:>10.3f} {:>10.4f} {:>9.3f}'.format(epoch, train_loss, train_acc, val_loss, val_acc))

# ---------- 5. Restore the best weights ----------
model.load_state_dict(best_state)
final_loss, final_acc = run_epoch(val_loader, train=False)
print('\nbest epoch: {} | restored model -> val loss {:.4f}, val accuracy {:.3f}'.format(best_epoch, final_loss, final_acc))

# ---------- 6. Predict on new points ----------
model.eval()
with torch.no_grad():
    points = torch.tensor([[0.0, 0.0], [2.0, 2.0], [0.5, 0.5], [-2.0, 0.0]], device=device)
    preds = model(points).argmax(dim=1)
print('predictions for the points (0,0), (2,2), (0.5,0.5), (-2,0):', preds.tolist(), '(1 = outside the circle)')
