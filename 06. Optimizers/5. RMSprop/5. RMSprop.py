"""
05. RMSprop

Concept:
    RMSprop fixes Adagrad's shrinking learning rate by using a moving average
    of squared gradients instead of their sum.
        E = alpha * E + (1 - alpha) * g^2         (alpha is usually 0.99)
        w = w - lr * g / (sqrt(E) + eps)
    Old gradients are forgotten, so the step size does not decay to zero.
"""
import torch


def grad_of(p):
    return torch.stack([p[0], 50 * p[1]])


def f(p):
    return 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)


# ---------- 1. Manual RMSprop equals torch.optim.RMSprop ----------
lr, alpha, eps = 0.05, 0.99, 1e-8
p_torch = torch.tensor([5.0, 1.0], dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.RMSprop([p_torch], lr=lr, alpha=alpha, eps=eps)

p_manual = torch.tensor([5.0, 1.0], dtype=torch.float64)
E = torch.zeros(2, dtype=torch.float64)

for step in range(30):
    optimizer.zero_grad()
    f(p_torch).backward()
    optimizer.step()

    g = grad_of(p_manual)
    E = alpha * E + (1 - alpha) * g * g
    p_manual = p_manual - lr * g / (torch.sqrt(E) + eps)

print('manual RMSprop equals torch.optim.RMSprop:', torch.allclose(p_torch.detach(), p_manual))
print('position after 30 steps:', [round(v, 4) for v in p_manual.tolist()])

# ---------- 2. Adagrad sum vs RMSprop average ----------
G, E, a = 0.0, 0.0, 0.99
print('\nconstant gradient 1.0 for 1000 steps')
for step in range(1, 1001):
    G += 1.0
    E = a * E + (1 - a) * 1.0
    if step in (1, 10, 100, 1000):
        print('  step {:4d} | Adagrad scale 1/sqrt(G) = {:.4f} | RMSprop scale 1/sqrt(E) = {:.4f}'.format(
            step, 1 / G ** 0.5, 1 / E ** 0.5))
print('Adagrad keeps shrinking, RMSprop settles near 1.')

# ---------- 3. Each parameter is scaled by its own gradient size ----------
print('\nupdate size is similar for small and large gradients')
for grad_scale in [0.01, 1.0, 100.0]:
    p = torch.tensor([1.0], requires_grad=True)
    opt = torch.optim.RMSprop([p], lr=0.01)
    for _ in range(50):
        opt.zero_grad()
        (grad_scale * p).sum().backward()                   # gradient = grad_scale
        opt.step()
    print('  gradient {:>6} -> total change after 50 steps: {:.4f}'.format(grad_scale, 1.0 - p.item()))

# ---------- 4. Options in PyTorch ----------
model = torch.nn.Linear(3, 1)
opt = torch.optim.RMSprop(model.parameters(), lr=0.01, alpha=0.99, momentum=0.9, centered=True)
print('\nRMSprop with momentum and centered=True created:', opt.defaults['centered'])
