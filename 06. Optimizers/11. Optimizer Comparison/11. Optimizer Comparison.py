"""
11. Optimizer Comparison

We train the same small network from the same starting weights with each optimizer
and compare how fast the loss goes down. Results depend on the learning rate and
the problem, so treat this as an illustration, not a ranking.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Problem: fit y = sin(x) with a small MLP ----------
torch.manual_seed(0)
X = torch.linspace(-3, 3, 200).unsqueeze(1)
y = torch.sin(X)

base_model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))

optimizers = {
    'SGD': lambda ps: torch.optim.SGD(ps, lr=0.05),
    'SGD + momentum': lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9),
    'Adagrad': lambda ps: torch.optim.Adagrad(ps, lr=0.1),
    'RMSprop': lambda ps: torch.optim.RMSprop(ps, lr=0.01),
    'Adam': lambda ps: torch.optim.Adam(ps, lr=0.01),
    'AdamW': lambda ps: torch.optim.AdamW(ps, lr=0.01, weight_decay=0.01),
}

steps = 300
report_at = [1, 10, 50, 100, 300]
history = {}

for name, make_optimizer in optimizers.items():
    model = copy.deepcopy(base_model)                       # identical starting weights
    optimizer = make_optimizer(model.parameters())
    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = F.mse_loss(model(X), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    history[name] = losses

# ---------- Table of the loss at selected steps ----------
header = '{:<16}'.format('optimizer') + ''.join('{:>11}'.format('step ' + str(s)) for s in report_at)
print(header)
print('-' * len(header))
for name, losses in history.items():
    print('{:<16}'.format(name) + ''.join('{:>11.5f}'.format(losses[s - 1]) for s in report_at))

best = min(history, key=lambda n: history[n][-1])
print('\nlowest final loss in this run:', best)

# ---------- Summary of characteristics ----------
print('\n{:<16} {:<44} {}'.format('optimizer', 'idea', 'typical lr'))
rows = [
    ('SGD', 'step against the mini-batch gradient', '0.01 - 0.1'),
    ('SGD + momentum', 'keeps a velocity of past gradients', '0.01 - 0.1'),
    ('Adagrad', 'per-parameter lr, shrinks with the sum of g^2', '0.01 - 0.1'),
    ('RMSprop', 'per-parameter lr from a moving average of g^2', '1e-3 - 1e-2'),
    ('Adam', 'momentum + RMSprop + bias correction', '1e-4 - 1e-3'),
    ('AdamW', 'Adam with decoupled weight decay', '1e-4 - 1e-3'),
]
for row in rows:
    print('{:<16} {:<44} {}'.format(*row))

print('\nRule of thumb: start with AdamW (lr 1e-3). Use SGD + momentum with a')
print('learning rate schedule when you want the best final accuracy and can tune it.')
