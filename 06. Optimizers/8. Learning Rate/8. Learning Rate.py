"""
08. Learning Rate

Concept:
    The learning rate (lr) is the step size of every update.
    - too small : training is very slow
    - too large : loss oscillates or explodes
    - just right: loss goes down quickly and steadily
    It is the most important hyperparameter to tune.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. Minimize f(x) = x^2 starting from x = 5 ----------
# update: x = x - lr * 2x = x * (1 - 2 lr)
def run(lr, steps=20):
    x = torch.tensor(5.0, requires_grad=True)
    optimizer = torch.optim.SGD([x], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        (x ** 2).backward()
        optimizer.step()
    return x.item()


print('x after 20 steps (minimum is 0):')
for lr, note in [(0.001, 'too small: barely moves'),
                 (0.1, 'good: steady progress'),
                 (0.5, 'perfect for this function: lands on 0'),
                 (0.9, 'oscillates but still converges'),
                 (1.0, 'bounces between +5 and -5'),
                 (1.1, 'too large: diverges')]:
    print('  lr = {:<6} -> x = {:>10.4f}   {}'.format(lr, run(lr), note))

# ---------- 2. Learning rate search on linear regression ----------
torch.manual_seed(0)
X = torch.randn(100, 1)
y = 2 * X + 1 + 0.1 * torch.randn(100, 1)

print('\nloss after 100 steps for different learning rates:')
for lr in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
    torch.manual_seed(1)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(100):
        optimizer.zero_grad()
        loss = F.mse_loss(model(X), y)
        loss.backward()
        optimizer.step()
    print('  lr = {:<7} -> loss = {:.4g}'.format(lr, loss.item()))

# ---------- 3. Reading and changing the learning rate ----------
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
print('\ncurrent lr:', optimizer.param_groups[0]['lr'])
for group in optimizer.param_groups:
    group['lr'] *= 0.1                                      # manual decay
print('after multiplying by 0.1:', optimizer.param_groups[0]['lr'])

# ---------- 4. Different learning rates for different layers ----------
optimizer = torch.optim.SGD(
    [{'params': model[0].parameters(), 'lr': 0.001},        # first layer: small lr
     {'params': model[2].parameters()}],                    # uses the default lr below
    lr=0.1,
)
print('learning rate per group:', [g['lr'] for g in optimizer.param_groups])

# ---------- 5. Typical starting points ----------
for name, value in [('SGD', '0.01 - 0.1'), ('SGD + momentum', '0.01 - 0.1'),
                    ('Adam / AdamW', '1e-4 - 1e-3'), ('Fine-tuning a pretrained model', '1e-5 - 1e-4')]:
    print('{:<30} {}'.format(name, value))
