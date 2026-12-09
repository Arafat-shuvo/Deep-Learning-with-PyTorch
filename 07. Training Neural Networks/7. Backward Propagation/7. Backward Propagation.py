"""
07. Backward Propagation

Concept:
    loss.backward() computes the gradient of the loss with respect to every parameter
    and stores it in param.grad. The optimizer then uses these gradients.
    Useful tools: gradient inspection, gradient clipping, numerical gradient checking.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.randn(64, 2)
y = ((X ** 2).sum(dim=1) > 1.5).long()

model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))

# ---------- 1. Gradients before and after backward ----------
print('before backward, grad is None:', model[0].weight.grad is None)
loss = F.cross_entropy(model(X), y)
loss.backward()
print('\nafter backward:')
for name, p in model.named_parameters():
    print('  {:<10} grad shape {} | grad norm {:.4f}'.format(name, tuple(p.grad.shape), p.grad.norm().item()))

# ---------- 2. Check that all gradients are finite ----------
all_finite = all(torch.isfinite(p.grad).all() for p in model.parameters())
print('\nall gradients finite:', all_finite)

# ---------- 3. Numerical gradient check (finite differences) ----------
dmodel = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2)).double()
Xd = X.double()


def compute_loss():
    return F.cross_entropy(dmodel(Xd), y)


dmodel.zero_grad()
compute_loss().backward()
w = dmodel[0].weight
analytic = w.grad[0, 0].item()

eps = 1e-6
with torch.no_grad():
    w[0, 0] += eps
    loss_plus = compute_loss().item()
    w[0, 0] -= 2 * eps
    loss_minus = compute_loss().item()
    w[0, 0] += eps
numeric = (loss_plus - loss_minus) / (2 * eps)
print('\nautograd gradient  :', analytic)
print('numerical gradient:', numeric)
print('relative difference:', abs(analytic - numeric) / max(abs(analytic), 1e-12))

# ---------- 4. Gradient clipping ----------
model.zero_grad()
F.cross_entropy(model(X * 20), y).backward()                  # large inputs give large gradients
norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
norm_after = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))
print('\ngradient norm before clipping: {:.4f}'.format(norm_before.item()))
print('gradient norm after clipping : {:.4f} (max_norm = 1.0)'.format(norm_after.item()))

# ---------- 5. Vanishing gradients in a deep network ----------
def gradient_norms(activation):
    torch.manual_seed(0)
    layers = []
    for _ in range(10):
        layers += [nn.Linear(32, 32), activation()]
    net = nn.Sequential(*layers, nn.Linear(32, 2))
    F.cross_entropy(net(torch.randn(64, 32)), torch.randint(0, 2, (64,))).backward()
    return [net[i].weight.grad.norm().item() for i in range(0, 20, 2)]


sig = gradient_norms(nn.Sigmoid)
relu = gradient_norms(nn.ReLU)
print('\ngradient norm of the first layer vs the last hidden layer')
print('  sigmoid: first {:.2e} | last {:.2e}'.format(sig[0], sig[-1]))
print('  relu   : first {:.2e} | last {:.2e}'.format(relu[0], relu[-1]))
print('Sigmoid gradients shrink layer by layer on the way back (vanishing gradients).')
