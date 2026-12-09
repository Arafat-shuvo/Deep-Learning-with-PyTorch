"""
02. Stochastic Gradient Descent (SGD)

Concept:
    SGD updates the weights using the gradient of a small random mini-batch
    instead of the whole dataset.
        w = w - lr * gradient(mini-batch)
    - many cheap, noisy updates per epoch
    - the noise can help escape poor regions
    - torch.optim.SGD is the PyTorch implementation
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(1000, 1)
y = 2 * X + 1 + 0.1 * torch.randn(1000, 1)


# ---------- 1. Effect of the batch size ----------
def train(batch_size, epochs=5, lr=0.05):
    torch.manual_seed(1)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    updates = 0
    for epoch in range(epochs):
        perm = torch.randperm(X.size(0))                  # shuffle every epoch
        for i in range(0, X.size(0), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = F.mse_loss(model(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
            updates += 1
    return updates, model.weight.item(), F.mse_loss(model(X), y).item()


print('5 epochs, true weight = 2.0')
print('{:>10} {:>9} {:>9} {:>10}'.format('batch size', 'updates', 'weight', 'loss'))
for bs in [1000, 100, 10]:
    updates, weight, loss = train(bs)
    print('{:>10} {:>9} {:>9.3f} {:>10.5f}'.format(bs, updates, weight, loss))

# ---------- 2. Manual SGD update equals torch.optim.SGD ----------
torch.manual_seed(2)
m_optim = nn.Linear(1, 1)
m_manual = copy.deepcopy(m_optim)
optimizer = torch.optim.SGD(m_optim.parameters(), lr=0.1)
xb, yb = X[:32], y[:32]

for _ in range(5):
    optimizer.zero_grad()
    F.mse_loss(m_optim(xb), yb).backward()
    optimizer.step()

    m_manual.zero_grad()
    F.mse_loss(m_manual(xb), yb).backward()
    with torch.no_grad():
        for p in m_manual.parameters():
            p -= 0.1 * p.grad                              # w = w - lr * grad

print('\nmanual SGD equals torch.optim.SGD:',
      torch.allclose(m_optim.weight, m_manual.weight) and torch.allclose(m_optim.bias, m_manual.bias))

# ---------- 3. The usual way: DataLoader + SGD ----------
dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
for epoch in range(5):
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = F.mse_loss(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * xb.size(0)
    print('epoch {} | average loss {:.5f}'.format(epoch + 1, total / len(dataset)))
print('learned weight = {:.3f}, bias = {:.3f} (true 2, 1)'.format(model.weight.item(), model.bias.item()))
