"""
07. Zero Gradients

Concept:
    Because gradients accumulate, we must clear them before every new backward pass.
    Otherwise old gradients mix with new ones and training goes wrong.
    Options: tensor.grad.zero_(), optimizer.zero_grad(), model.zero_grad().
"""
import torch
import torch.nn as nn

# ---------- Without zeroing ----------
w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    (w * 2).backward()
    print('no zeroing, step', i + 1, '-> grad =', w.grad.item())    # 2, 4, 6

# ---------- With zeroing ----------
w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    if w.grad is not None:
        w.grad.zero_()
    (w * 2).backward()
    print('with zeroing, step', i + 1, '-> grad =', w.grad.item())  # 2, 2, 2

# ---------- optimizer.zero_grad() ----------
model = nn.Linear(2, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
x = torch.ones(1, 2)

model(x).sum().backward()
print('\nbefore zero_grad:', model.weight.grad)

optimizer.zero_grad()                              # default: set_to_none=True
print('after zero_grad (set_to_none=True):', model.weight.grad)    # None, saves memory

model(x).sum().backward()
optimizer.zero_grad(set_to_none=False)             # fill with zeros instead
print('after zero_grad (set_to_none=False):', model.weight.grad)

# ---------- Correct training loop order ----------
X = torch.randn(32, 2)
y = X @ torch.tensor([[2.0], [-1.0]]) + 0.5
loss_fn = nn.MSELoss()
model = nn.Linear(2, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(200):
    optimizer.zero_grad()              # 1. clear old gradients
    loss = loss_fn(model(X), y)        # 2. forward pass and loss
    loss.backward()                    # 3. compute new gradients
    optimizer.step()                   # 4. update the weights

print('\nfinal loss:', round(loss.item(), 6))
print('weights:', model.weight.data.flatten(), '(true: 2, -1)')
print('bias   :', model.bias.data, '(true: 0.5)')
