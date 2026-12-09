"""
03. Momentum

Concept:
    Momentum keeps a running velocity of past gradients, like a ball rolling downhill.
        v = mu * v + gradient
        w = w - lr * v          (mu is usually 0.9)
    It speeds up movement along consistent directions and damps oscillations.
    Nesterov momentum looks ahead: it uses (gradient + mu * v) for the step.
"""
import torch


def f(p):
    # steep along y (curvature 50), shallow along x (curvature 1)
    return 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)


def steps_to_converge(make_optimizer, max_steps=3000, tol=1e-3):
    p = torch.tensor([5.0, 1.0], requires_grad=True)
    optimizer = make_optimizer([p])
    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        f(p).backward()
        optimizer.step()
        if f(p).item() < tol:
            return step
    return None


# ---------- 1. Speed comparison ----------
lr = 0.03
print('steps until f < 0.001 (lr = {}):'.format(lr))
print('  plain SGD         :', steps_to_converge(lambda ps: torch.optim.SGD(ps, lr=lr)))
print('  momentum 0.9      :', steps_to_converge(lambda ps: torch.optim.SGD(ps, lr=lr, momentum=0.9)))
print('  nesterov 0.9      :', steps_to_converge(lambda ps: torch.optim.SGD(ps, lr=lr, momentum=0.9, nesterov=True)))

# ---------- 2. Manual momentum equals torch.optim.SGD(momentum=0.9) ----------
mu, lr = 0.9, 0.03
p_torch = torch.tensor([5.0, 1.0], dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.SGD([p_torch], lr=lr, momentum=mu)

p_manual = torch.tensor([5.0, 1.0], dtype=torch.float64)
velocity = torch.zeros(2, dtype=torch.float64)

for step in range(20):
    optimizer.zero_grad()
    f(p_torch).backward()
    optimizer.step()

    grad = torch.stack([p_manual[0], 50 * p_manual[1]])     # analytic gradient of f
    velocity = mu * velocity + grad
    p_manual = p_manual - lr * velocity

print('\nmanual momentum equals torch.optim.SGD:', torch.allclose(p_torch.detach(), p_manual))

# ---------- 3. The velocity builds up ----------
# A constant gradient of 1: velocity approaches 1 / (1 - mu) = 10
v = 0.0
for step in range(1, 51):
    v = mu * v + 1.0
    if step in (1, 5, 10, 25, 50):
        print('step {:2d} | velocity = {:.3f}'.format(step, v))
print('with mu = 0.9 the effective step becomes about 10 times larger on a steady slope.')
