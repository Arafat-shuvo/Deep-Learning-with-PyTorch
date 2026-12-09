"""
01. Gradient Descent

Concept:
    Gradient descent minimizes a loss by repeatedly stepping against the gradient:
        w = w - lr * dL/dw
    - lr (learning rate) controls the step size
    - the gradient points uphill, so we move the opposite way
    - batch gradient descent uses ALL training data for every step
"""
import torch


# ---------- 1. Minimize f(x) = (x - 3)^2 by hand ----------
def f(x):
    return (x - 3) ** 2


def grad_f(x):
    return 2 * (x - 3)


x, lr = 0.0, 0.1
print('manual gradient descent (minimum is at x = 3)')
for step in range(1, 26):
    x = x - lr * grad_f(x)
    if step % 5 == 0:
        print('  step {:2d} | x = {:.4f} | f(x) = {:.6f}'.format(step, x, f(x)))

# ---------- 2. Same thing with autograd ----------
x = torch.tensor(0.0, requires_grad=True)
for step in range(25):
    loss = f(x)
    loss.backward()
    with torch.no_grad():
        x -= lr * x.grad
    x.grad.zero_()
print('\nautograd result: x = {:.4f}'.format(x.item()))

# ---------- 3. Batch gradient descent for linear regression ----------
torch.manual_seed(0)
X = torch.randn(100, 1)
y = 2 * X + 1 + 0.1 * torch.randn(100, 1)            # true w = 2, b = 1

w = torch.zeros(1, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.1
print('\nbatch gradient descent (every step uses all 100 samples)')
for epoch in range(1, 101):
    pred = X @ w + b
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_()
    b.grad.zero_()
    if epoch % 25 == 0:
        print('  epoch {:3d} | loss {:.4f} | w = {:.3f} | b = {:.3f}'.format(epoch, loss.item(), w.item(), b.item()))

# ---------- 4. Different curvature in each direction ----------
# f(x, y) = x^2 + 10 y^2 is steep along y and shallow along x.
p = torch.tensor([4.0, 1.0], requires_grad=True)
lr = 0.05
print('\nf(x, y) = x^2 + 10y^2, starting at (4, 1)')
for step in range(1, 51):
    loss = p[0] ** 2 + 10 * p[1] ** 2
    loss.backward()
    with torch.no_grad():
        p -= lr * p.grad
    p.grad.zero_()
    if step in (1, 10, 50):
        print('  step {:2d} | x = {:.4f}, y = {:.4f}'.format(step, p[0].item(), p[1].item()))
print('y shrinks fast while x is still far from 0: this slow direction is why momentum helps.')
