"""
06. Adam

Concept:
    Adam combines momentum (first moment) with RMSprop (second moment).
        m = b1 * m + (1 - b1) * g           average of gradients
        v = b2 * v + (1 - b2) * g^2         average of squared gradients
        m_hat = m / (1 - b1^t)              bias correction
        v_hat = v / (1 - b2^t)
        w = w - lr * m_hat / (sqrt(v_hat) + eps)
    Defaults: lr = 0.001, betas = (0.9, 0.999), eps = 1e-8.
"""
import torch


def grad_of(p):
    return torch.stack([p[0], 50 * p[1]])


def f(p):
    return 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)


# ---------- 1. Manual Adam equals torch.optim.Adam ----------
lr, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
p_torch = torch.tensor([5.0, 1.0], dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([p_torch], lr=lr, betas=(b1, b2), eps=eps)

p_manual = torch.tensor([5.0, 1.0], dtype=torch.float64)
m = torch.zeros(2, dtype=torch.float64)
v = torch.zeros(2, dtype=torch.float64)

for t in range(1, 51):
    optimizer.zero_grad()
    f(p_torch).backward()
    optimizer.step()

    g = grad_of(p_manual)
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    p_manual = p_manual - lr * m_hat / (torch.sqrt(v_hat) + eps)

print('manual Adam equals torch.optim.Adam:', torch.allclose(p_torch.detach(), p_manual, atol=1e-8))
print('position after 50 steps:', [round(x, 4) for x in p_manual.tolist()])

# ---------- 2. Step size does not depend on the gradient scale ----------
print('\nfirst Adam step for gradients of very different size (lr = 0.1):')
for scale in [0.001, 1.0, 1000.0]:
    p = torch.tensor([0.0], requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.1)
    opt.zero_grad()
    (scale * p).sum().backward()                           # gradient = scale
    opt.step()
    print('  gradient {:>8} -> change {:.4f}'.format(scale, abs(p.item())))

# ---------- 3. Why bias correction is needed ----------
g, b1 = 1.0, 0.9
m = 0.0
m = b1 * m + (1 - b1) * g
print('\nfirst moment after step 1 (no correction):', round(m, 4), '| corrected:', round(m / (1 - b1), 4))

# ---------- 4. Compare with SGD on the same problem ----------
def run(make_optimizer, steps=100):
    p = torch.tensor([5.0, 1.0], requires_grad=True)
    opt = make_optimizer([p])
    for _ in range(steps):
        opt.zero_grad()
        f(p).backward()
        opt.step()
    return f(p).item()


print('\nfinal loss after 100 steps:')
print('  SGD  lr=0.03 :', '{:.6f}'.format(run(lambda ps: torch.optim.SGD(ps, lr=0.03))))
print('  Adam lr=0.1  :', '{:.6f}'.format(run(lambda ps: torch.optim.Adam(ps, lr=0.1))))

# ---------- 5. Typical usage ----------
model = torch.nn.Linear(3, 1)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print('\ndefault betas:', optimizer.defaults['betas'], '| eps:', optimizer.defaults['eps'])
