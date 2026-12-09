"""
04. Adagrad

Concept:
    Adagrad gives every parameter its own learning rate.
        G = G + g^2                       (sum of ALL past squared gradients)
        w = w - lr * g / (sqrt(G) + eps)
    Parameters with large past gradients get smaller steps, rarely updated
    parameters keep larger steps (good for sparse features).
    Weakness: G only grows, so the learning rate keeps shrinking and can stall.
"""
import torch


def grad_of(p):
    # gradient of f(p) = 0.5 * (p0^2 + 50 * p1^2)
    return torch.stack([p[0], 50 * p[1]])


def f(p):
    return 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)


# ---------- 1. Manual Adagrad equals torch.optim.Adagrad ----------
lr, eps = 0.5, 1e-10
p_torch = torch.tensor([5.0, 1.0], dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adagrad([p_torch], lr=lr, eps=eps)

p_manual = torch.tensor([5.0, 1.0], dtype=torch.float64)
G = torch.zeros(2, dtype=torch.float64)

for step in range(30):
    optimizer.zero_grad()
    f(p_torch).backward()
    optimizer.step()

    g = grad_of(p_manual)
    G = G + g * g
    p_manual = p_manual - lr * g / (torch.sqrt(G) + eps)

print('manual Adagrad equals torch.optim.Adagrad:', torch.allclose(p_torch.detach(), p_manual))
print('position after 30 steps:', p_manual.tolist())

# ---------- 2. Effective learning rate per parameter ----------
# x has small gradients and y has large gradients, so y gets a smaller step size.
p = torch.tensor([5.0, 1.0], requires_grad=True)
optimizer = torch.optim.Adagrad([p], lr=0.5)
print('\nfirst step sizes (gradients are [5, 50]):')
before = p.detach().clone()
optimizer.zero_grad()
f(p).backward()
optimizer.step()
print('  change in x and y:', (before - p.detach()).tolist(), '-> both about lr = 0.5')

# ---------- 3. The learning rate shrinks over time ----------
G, lr = 0.0, 0.5
print('\nconstant gradient 1.0: effective lr = lr / sqrt(G)')
for step in range(1, 101):
    G += 1.0
    if step in (1, 10, 50, 100):
        print('  step {:3d} | effective lr = {:.4f}'.format(step, lr / G ** 0.5))

# ---------- 4. Typical usage ----------
model = torch.nn.Linear(3, 1)
optimizer = torch.optim.Adagrad(model.parameters(), lr=0.01)    # defaults: lr=0.01, eps=1e-10
print('\noptimizer:', optimizer.__class__.__name__, '| lr =', optimizer.param_groups[0]['lr'])
