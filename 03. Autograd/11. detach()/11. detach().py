"""
11. detach()

Concept:
    tensor.detach() returns a new tensor that shares the same data but is cut
    off from the computational graph. No gradient flows through it.
    Use it to stop gradients, convert to NumPy, log values, or build targets.
"""
import torch

# ---------- Basic behavior ----------
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
z = y.detach()
print('y.requires_grad:', y.requires_grad, '| z.requires_grad:', z.requires_grad)

# ---------- Stopping the gradient flow ----------
def run(use_detach):
    x = torch.tensor(3.0, requires_grad=True)
    y = x ** 2
    if use_detach:
        y = y.detach()                     # y is now treated as a constant
    out = y * x
    out.backward()
    return x.grad.item()

print('\nwithout detach: d(out)/dx =', run(False), '(x^3 -> 3x^2 = 27)')
print('with detach   : d(out)/dx =', run(True), '(y is constant 9, so out = 9x -> 9)')

# ---------- Converting to NumPy ----------
t = torch.tensor([1.0, 2.0], requires_grad=True)
try:
    t.numpy()
except RuntimeError as err:
    print('\nnumpy() error:', err)
arr = t.detach().numpy()
print('detach().numpy():', arr)

# ---------- Shared memory ----------
d = t.detach()
d[0] = 100.0
print('\nchanging the detached tensor also changes the original:', t)

# ---------- Independent copy ----------
independent = t.detach().clone()
independent[0] = -1.0
print('after editing the clone, original is still:', t)

# ---------- Logging the loss ----------
w = torch.tensor(2.0, requires_grad=True)
running_loss = 0.0
for step in range(3):
    loss = (w * step - 1) ** 2
    running_loss += loss.detach().item()   # does not keep the graph alive
print('\nrunning loss:', running_loss)

# ---------- Use case: fixed target (as in target networks) ----------
online = torch.tensor([1.0, 2.0], requires_grad=True)
target = (online * 0.9).detach()           # treated as a constant label
loss = ((online - target) ** 2).sum()
loss.backward()
print('gradient with fixed target:', online.grad)     # 2 * (online - target)
