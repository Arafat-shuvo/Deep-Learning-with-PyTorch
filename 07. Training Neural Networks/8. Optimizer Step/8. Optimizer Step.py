"""
08. Optimizer Step

Concept:
    optimizer.step() reads param.grad and updates the weights.
    The order inside every iteration:
        1. optimizer.zero_grad()   clear old gradients
        2. loss = ...              forward pass
        3. loss.backward()         compute new gradients
        4. optimizer.step()        update the weights
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.randn(64, 2)
y = ((X ** 2).sum(dim=1) > 1.5).long()

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# ---------- 1. step() changes the weights ----------
before = model[0].weight.detach().clone()
optimizer.zero_grad()
F.cross_entropy(model(X), y).backward()
grad = model[0].weight.grad.clone()
optimizer.step()
after = model[0].weight.detach().clone()
print('weights changed:', not torch.equal(before, after))
print('equals w - lr * grad:', torch.allclose(after, before - 0.1 * grad))

# ---------- 2. step() without backward does nothing ----------
fresh_model = nn.Linear(2, 1)
fresh_opt = torch.optim.SGD(fresh_model.parameters(), lr=0.1)
w_before = fresh_model.weight.detach().clone()
fresh_opt.step()                                             # gradients are None
print('\nstep without gradients leaves weights unchanged:', torch.equal(w_before, fresh_model.weight))

# ---------- 3. Forgetting zero_grad ----------
m = nn.Linear(2, 1)
opt = torch.optim.SGD(m.parameters(), lr=0.1)
xb = torch.randn(8, 2)
m(xb).sum().backward()
norm_once = m.weight.grad.norm().item()
m(xb).sum().backward()                                       # no zero_grad in between
norm_twice = m.weight.grad.norm().item()
print('\ngradient norm after 1 backward: {:.4f} | after 2 without zero_grad: {:.4f}'.format(norm_once, norm_twice))

# ---------- 4. Gradient clipping goes between backward and step ----------
opt.zero_grad()
(m(xb * 100).sum()).backward()
torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
opt.step()
print('clipped step done, gradient norm now {:.4f}'.format(m.weight.grad.norm().item()))

# ---------- 5. Loss goes down over steps ----------
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
print('\ntraining on one batch:')
for step in range(1, 101):
    optimizer.zero_grad()                                    # 1
    loss = F.cross_entropy(model(X), y)                      # 2
    loss.backward()                                          # 3
    optimizer.step()                                         # 4
    if step in (1, 10, 50, 100):
        print('  step {:3d} | loss {:.4f}'.format(step, loss.item()))

# ---------- 6. What the optimizer remembers ----------
state = optimizer.state_dict()
first_param_state = state['state'][0]
print('\nAdam keeps per-parameter state:', list(first_param_state.keys()))
print('param_groups lr:', state['param_groups'][0]['lr'])

# ---------- 7. Update the learning rate manually ----------
for group in optimizer.param_groups:
    group['lr'] = 0.001
print('new lr:', optimizer.param_groups[0]['lr'])
