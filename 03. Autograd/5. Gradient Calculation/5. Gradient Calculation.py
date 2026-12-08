"""
05. Gradient Calculation

Concept:
    We compute gradients by hand (analytically) and with autograd, then compare.
    Model: y_pred = w * x + b,   Loss: MSE = mean((y_pred - y)^2)
        dL/dw = mean(2 * (y_pred - y) * x)
        dL/db = mean(2 * (y_pred - y))
"""
import torch

torch.manual_seed(0)
X = torch.randn(20)
y_true = 3 * X + 2 + 0.1 * torch.randn(20)       # true w = 3, true b = 2

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# ---------- Autograd ----------
y_pred = w * X + b
loss = ((y_pred - y_true) ** 2).mean()
loss.backward()

# ---------- Manual formulas ----------
with torch.no_grad():
    error = y_pred - y_true
    dw = (2 * error * X).mean()
    db = (2 * error).mean()

print('autograd dL/dw:', w.grad.item(), '| manual:', dw.item())
print('autograd dL/db:', b.grad.item(), '| manual:', db.item())
print('match:', torch.allclose(w.grad, dw) and torch.allclose(b.grad, db))

# ---------- Gradient descent using the gradients ----------
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
lr = 0.1
for step in range(100):
    loss = ((w * X + b - y_true) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_()
    b.grad.zero_()
    if step % 25 == 0:
        print('step {:3d} | loss {:.4f}'.format(step, loss.item()))
print('learned w = {:.3f}, b = {:.3f} (true: 3, 2)'.format(w.item(), b.item()))

# ---------- Numerical gradient check ----------
# gradcheck compares autograd with finite differences (needs float64)
z = torch.randn(3, dtype=torch.double, requires_grad=True)
print('\ngradcheck passed:', torch.autograd.gradcheck(lambda t: (t ** 3).sum(), (z,)))
