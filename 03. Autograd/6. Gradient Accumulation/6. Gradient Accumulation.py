"""
06. Gradient Accumulation

Concept:
    By default backward() ADDS new gradients to the existing .grad values.
    This is useful when the batch does not fit in memory: split it into
    micro-batches, call backward() on each, then do one optimizer step.
    Divide each micro-batch loss by the number of steps to get the same
    result as one large batch.
"""
import torch
import torch.nn as nn

# ---------- Gradients accumulate ----------
w = torch.tensor(2.0, requires_grad=True)
for i in range(3):
    loss = w * 3
    loss.backward()
    print('after backward', i + 1, '-> w.grad =', w.grad.item())   # 3, 6, 9

# ---------- Accumulation equals one big batch ----------
torch.manual_seed(0)
model = nn.Linear(3, 1)
loss_fn = nn.MSELoss()
X = torch.randn(8, 3)
y = torch.randn(8, 1)

# Full batch gradient
model.zero_grad()
loss_fn(model(X), y).backward()
full_grads = [p.grad.clone() for p in model.parameters()]

# Four micro-batches of size 2
model.zero_grad()
steps = 4
for xb, yb in zip(X.chunk(steps), y.chunk(steps)):
    loss = loss_fn(model(xb), yb) / steps          # scale the loss
    loss.backward()
accum_grads = [p.grad.clone() for p in model.parameters()]

for full, accum in zip(full_grads, accum_grads):
    print('\nfull batch :', full.flatten())
    print('accumulated:', accum.flatten())
    print('equal      :', torch.allclose(full, accum, atol=1e-6))

# ---------- Training loop pattern ----------
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
accumulation_steps = 4
optimizer.zero_grad()
for i, (xb, yb) in enumerate(zip(X.chunk(8), y.chunk(8))):
    loss = loss_fn(model(xb), yb) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:          # update every 4 micro-batches
        optimizer.step()
        optimizer.zero_grad()
        print('optimizer step after micro-batch', i + 1)
