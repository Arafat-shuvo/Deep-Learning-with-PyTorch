"""
01. Derivatives and Gradients

Concept:
    The derivative tells how fast a function changes when its input changes a little.
        f'(x) = lim (h -> 0) of [f(x + h) - f(x)] / h
    The gradient is the vector of partial derivatives of a function with several inputs.
    In deep learning we use gradients of the loss to update the weights.
"""
import math

import torch

# ---------- 1. Derivative as a limit (numerical) ----------
def f(x):
    return x ** 2

x0, h = 3.0, 1e-5
numeric = (f(x0 + h) - f(x0)) / h
print('Numerical derivative of x^2 at x=3:', round(numeric, 4))      # about 6

# ---------- 2. The same derivative with autograd ----------
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()
print('Autograd derivative              :', x.grad.item())           # 6.0 (formula: 2x)

# ---------- 3. Common derivatives: autograd vs formula at x = 2 ----------
cases = {
    'x^3    -> 3x^2': (lambda t: t ** 3, lambda v: 3 * v ** 2),
    'sin(x) -> cos(x)': (torch.sin, math.cos),
    'exp(x) -> exp(x)': (torch.exp, math.exp),
    'log(x) -> 1/x': (torch.log, lambda v: 1 / v),
}
print()
for name, (fn, dfn) in cases.items():
    t = torch.tensor(2.0, requires_grad=True)
    fn(t).backward()
    print('{:<18} autograd={:.4f}  formula={:.4f}'.format(name, t.grad.item(), dfn(2.0)))

# ---------- 4. Partial derivatives (gradient) ----------
# f(x, y) = x^2 + 3xy  ->  df/dx = 2x + 3y,  df/dy = 3x
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(1.0, requires_grad=True)
f = x ** 2 + 3 * x * y
f.backward()
print('\ndf/dx =', x.grad.item(), '(expected 2*2 + 3*1 = 7)')
print('df/dy =', y.grad.item(), '(expected 3*2 = 6)')

# ---------- 5. Gradient of a vector input ----------
v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
loss = (v ** 2).sum()
(grad,) = torch.autograd.grad(loss, v)       # returns the gradient without storing it in v.grad
print('\nGradient of sum(v^2):', grad)       # 2 * v = [2, 4, 6]

# The gradient points in the direction of steepest increase.
# Gradient descent moves the opposite way: w = w - lr * grad
