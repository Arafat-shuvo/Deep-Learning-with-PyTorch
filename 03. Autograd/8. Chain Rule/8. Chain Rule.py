"""
08. Chain Rule

Concept:
    If y = f(u) and u = g(x), then   dy/dx = (dy/du) * (du/dx)
    Backpropagation applies the chain rule layer by layer, from the loss to the weights.
    If x reaches y through several paths, the contributions of all paths are added.
"""
import torch

# ---------- Example 1: y = sin(x^2) ----------
# u = x^2, y = sin(u)  ->  dy/dx = cos(u) * 2x
x = torch.tensor(1.5, requires_grad=True)
u = x ** 2
u.retain_grad()
y = torch.sin(u)
y.backward()

with torch.no_grad():
    dy_du = torch.cos(u)
    du_dx = 2 * x
    manual = dy_du * du_dx
print('dy/du  autograd:', u.grad.item(), '| manual:', dy_du.item())
print('dy/dx  autograd:', x.grad.item(), '| manual:', manual.item())

# ---------- Example 2: y = (3x + 2)^2 ----------
# dy/dx = 2 * (3x + 2) * 3
x = torch.tensor(1.0, requires_grad=True)
y = (3 * x + 2) ** 2
y.backward()
print('\nexample 2: autograd =', x.grad.item(), '| formula =', 2 * (3 * 1.0 + 2) * 3)

# ---------- Example 3: one neuron with sigmoid and squared loss ----------
# z = w*x, p = sigmoid(z), L = (p - t)^2
# dL/dw = dL/dp * dp/dz * dz/dw = 2(p - t) * p(1 - p) * x
x_in, target = torch.tensor(2.0), torch.tensor(1.0)
w = torch.tensor(0.5, requires_grad=True)
z = w * x_in
p = torch.sigmoid(z)
loss = (p - target) ** 2
loss.backward()

with torch.no_grad():
    manual = 2 * (p - target) * p * (1 - p) * x_in
print('\nneuron dL/dw autograd:', w.grad.item(), '| manual:', manual.item())

# ---------- Example 4: several paths are added ----------
# a = x^2, b = x^3, c = a * b = x^5
# dc/dx = b * 2x  +  a * 3x^2  = 5x^4
x = torch.tensor(2.0, requires_grad=True)
a = x ** 2
b = x ** 3
c = a * b
c.backward()
print('\nmulti-path autograd:', x.grad.item(), '| 5x^4 =', 5 * 2.0 ** 4)
