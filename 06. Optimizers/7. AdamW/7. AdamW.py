"""
07. AdamW

Concept:
    AdamW is Adam with DECOUPLED weight decay.
    - Adam + L2: the decay term wd * w is added to the gradient, so Adam's
      normalization changes how strong the decay really is.
    - AdamW: the weights are shrunk directly, independent of the gradient scaling:
          w = w * (1 - lr * wd)
          then the normal Adam update
    AdamW is the standard choice for transformers and many modern models.
"""
import torch


def f(p):
    return 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)


def grad_of(p):
    return torch.stack([p[0], 50 * p[1]])


# ---------- 1. Manual AdamW equals torch.optim.AdamW ----------
lr, b1, b2, eps, wd = 0.1, 0.9, 0.999, 1e-8, 0.1
p_torch = torch.tensor([5.0, 1.0], dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.AdamW([p_torch], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)

p_manual = torch.tensor([5.0, 1.0], dtype=torch.float64)
m = torch.zeros(2, dtype=torch.float64)
v = torch.zeros(2, dtype=torch.float64)

for t in range(1, 51):
    optimizer.zero_grad()
    f(p_torch).backward()
    optimizer.step()

    g = grad_of(p_manual)
    p_manual = p_manual * (1 - lr * wd)                    # decoupled decay
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    p_manual = p_manual - lr * m_hat / (torch.sqrt(v_hat) + eps)

print('manual AdamW equals torch.optim.AdamW:', torch.allclose(p_torch.detach(), p_manual, atol=1e-8))


# ---------- 2. Decay behavior: Adam + L2 vs AdamW ----------
# The loss gives zero gradient, so only the weight decay moves the weight.
def decay_only(optimizer_class, steps=100, **kwargs):
    w = torch.tensor([1.0], requires_grad=True)
    optimizer = optimizer_class([w], lr=0.01, **kwargs)
    for _ in range(steps):
        optimizer.zero_grad()
        (w * 0).sum().backward()
        optimizer.step()
    return w.item()


print('\nweight after 100 steps (start 1.0, lr 0.01, weight_decay 0.1):')
print('  Adam (L2 in gradient):', round(decay_only(torch.optim.Adam, weight_decay=0.1), 4))
print('  AdamW (decoupled)    :', round(decay_only(torch.optim.AdamW, weight_decay=0.1), 4))
print('  AdamW formula        :', round((1 - 0.01 * 0.1) ** 100, 4), '= (1 - lr * wd)^steps')
print('Adam + L2 shrinks at a rate set by lr only (the gradient is normalized),')
print('while AdamW decay is controlled by lr * weight_decay.')

# ---------- 3. Typical usage: no decay for biases ----------
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
decay = [p for n, p in model.named_parameters() if 'bias' not in n]
no_decay = [p for n, p in model.named_parameters() if 'bias' in n]
optimizer = torch.optim.AdamW(
    [{'params': decay, 'weight_decay': 0.01},
     {'params': no_decay, 'weight_decay': 0.0}],
    lr=1e-3,
)
print('\nparameter groups:', [(len(g['params']), g['weight_decay']) for g in optimizer.param_groups])
