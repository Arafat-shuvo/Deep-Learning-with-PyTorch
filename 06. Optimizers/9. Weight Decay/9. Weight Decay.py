"""
09. Weight Decay

Concept:
    Weight decay (L2 regularization) discourages large weights, which reduces overfitting.
        loss_total = loss + (wd / 2) * sum(w^2)
        gradient   = gradient + wd * w
    In torch.optim.SGD the weight_decay argument adds wd * w to the gradient.
    For Adam use AdamW, which decays the weights directly.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- 1. Manual weight decay equals the weight_decay argument ----------
torch.manual_seed(0)
X = torch.randn(32, 3)
y = torch.randn(32, 1)

m_optim = nn.Linear(3, 1)
m_manual = copy.deepcopy(m_optim)
lr, wd = 0.1, 0.01
optimizer = torch.optim.SGD(m_optim.parameters(), lr=lr, weight_decay=wd)

for _ in range(5):
    optimizer.zero_grad()
    F.mse_loss(m_optim(X), y).backward()
    optimizer.step()

    m_manual.zero_grad()
    F.mse_loss(m_manual(X), y).backward()
    with torch.no_grad():
        for p in m_manual.parameters():
            p -= lr * (p.grad + wd * p)                     # gradient + wd * w

print('manual decay equals SGD(weight_decay):', torch.allclose(m_optim.weight, m_manual.weight))

# ---------- 2. Decay shrinks weights when the loss gradient is zero ----------
w = torch.tensor([1.0], requires_grad=True)
optimizer = torch.optim.SGD([w], lr=0.1, weight_decay=0.5)
for step in range(1, 6):
    optimizer.zero_grad()
    (w * 0).sum().backward()
    optimizer.step()
    print('step {} | w = {:.4f}  (each step multiplies by 1 - lr * wd = 0.95)'.format(step, w.item()))

# ---------- 3. Effect on overfitting: few samples, many features ----------
torch.manual_seed(0)
X_train = torch.randn(20, 30)
y_train = 3 * X_train[:, :1] + 0.5 * torch.randn(20, 1)      # only the first feature matters
X_test = torch.randn(200, 30)
y_test = 3 * X_test[:, :1] + 0.5 * torch.randn(200, 1)

print('\n20 training samples, 30 features:')
for wd in [0.0, 0.01, 0.1]:
    torch.manual_seed(1)
    model = nn.Linear(30, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=wd)
    for _ in range(3000):
        optimizer.zero_grad()
        F.mse_loss(model(X_train), y_train).backward()
        optimizer.step()
    with torch.no_grad():
        train_loss = F.mse_loss(model(X_train), y_train).item()
        test_loss = F.mse_loss(model(X_test), y_test).item()
    print('  wd = {:<5} | weight norm = {:.3f} | train loss = {:.4f} | test loss = {:.4f}'.format(
        wd, model.weight.norm().item(), train_loss, test_loss))
print('Weight decay lowers the weight norm and trades a little training loss for stability.')

# ---------- 4. Usually do not decay biases ----------
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
decay = [p for n, p in model.named_parameters() if 'bias' not in n]
no_decay = [p for n, p in model.named_parameters() if 'bias' in n]
optimizer = torch.optim.SGD(
    [{'params': decay, 'weight_decay': 1e-4},
     {'params': no_decay, 'weight_decay': 0.0}],
    lr=0.1,
)
print('\ngroups (parameter count, weight_decay):', [(len(g['params']), g['weight_decay']) for g in optimizer.param_groups])
