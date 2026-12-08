"""
10. torch.no_grad()

Concept:
    Inside torch.no_grad() PyTorch does not build the computational graph.
    Use it for:
    - inference and evaluation (saves memory and time)
    - manual weight updates that must not be tracked
"""
import torch
import torch.nn as nn

# ---------- Tracking on and off ----------
x = torch.tensor([1.0, 2.0], requires_grad=True)

y = x * 2
print('normal       : requires_grad =', y.requires_grad, '| grad_fn =', y.grad_fn)

with torch.no_grad():
    z = x * 2
print('in no_grad   : requires_grad =', z.requires_grad, '| grad_fn =', z.grad_fn)

# ---------- As a decorator for inference ----------
model = nn.Linear(2, 1)

@torch.no_grad()
def predict(m, inputs):
    return m(inputs)

out = predict(model, torch.ones(1, 2))
print('\nprediction requires_grad:', out.requires_grad)

# ---------- Manual weight update ----------
w = torch.tensor(1.0, requires_grad=True)
loss = (w * 3 - 6) ** 2
loss.backward()                                    # dL/dw = 2 * (3 - 6) * 3 = -18

try:
    w -= 0.1 * w.grad                              # tracked in-place op on a leaf
except RuntimeError as err:
    print('\nWithout no_grad:', err)

with torch.no_grad():
    w -= 0.1 * w.grad                              # allowed and not tracked
print('After update inside no_grad: w =', w.item(), '(1 - 0.1 * -18 = 2.8)')

# ---------- Other ways to switch gradients off ----------
print('\ngrad enabled by default:', torch.is_grad_enabled())
with torch.set_grad_enabled(False):
    print('inside set_grad_enabled(False):', torch.is_grad_enabled())

with torch.inference_mode():                       # even faster, for pure inference
    r = model(torch.ones(1, 2))
print('inference_mode output requires_grad:', r.requires_grad)

# ---------- Evaluation loop pattern ----------
# model.eval()        -> changes layer behavior (Dropout, BatchNorm)
# torch.no_grad()     -> stops gradient tracking
# They do different things, so use both when evaluating:
model.eval()
with torch.no_grad():
    preds = model(torch.randn(5, 2))
print('\nevaluated', preds.shape[0], 'samples without building a graph')
model.train()
