"""
08. Chain Rule

Concept:
    If y = f(u) and u = g(x), then   dy/dx = (dy/du) * (du/dx)
    Backpropagation applies the chain rule layer by layer, from the loss to the weights.
    If x reaches y through several paths, the contributions of all paths are added.
"""
# বাংলা ব্যাখ্যা:
#   Chain rule: y = f(u) আর u = g(x) হলে dy/dx = (dy/du) × (du/dx)।
#   Backpropagation এই নিয়মটাই প্রতিটা layer-এ প্রয়োগ করে, loss থেকে weight পর্যন্ত পেছন দিকে।
#   x যদি একাধিক পথে y-এ পৌঁছায়, তাহলে সব পথের অবদান যোগ হয়।
import torch

# ---------- Example 1: y = sin(x^2) ----------
# u = x^2, y = sin(u)  ->  dy/dx = cos(u) * 2x
x = torch.tensor(1.5, requires_grad=True)
u = x ** 2
u.retain_grad()                      # মাঝের u-এর gradientও রাখা
y = torch.sin(u)
y.backward()

with torch.no_grad():
    dy_du = torch.cos(u)             # প্রথম অংশ: dy/du
    du_dx = 2 * x                    # দ্বিতীয় অংশ: du/dx
    manual = dy_du * du_dx           # দুটো গুণ করলে dy/dx (chain rule)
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
# বাংলা: একটা neuron-এর উদাহরণ— তিনটা ধাপের derivative গুণ করলে dL/dw পাওয়া যায়
x_in, target = torch.tensor(2.0), torch.tensor(1.0)
w = torch.tensor(0.5, requires_grad=True)
z = w * x_in
p = torch.sigmoid(z)                 # sigmoid activation
loss = (p - target) ** 2
loss.backward()

with torch.no_grad():
    manual = 2 * (p - target) * p * (1 - p) * x_in     # সূত্র বসিয়ে হাতে হিসাব
print('\nneuron dL/dw autograd:', w.grad.item(), '| manual:', manual.item())

# ---------- Example 4: several paths are added ----------
# a = x^2, b = x^3, c = a * b = x^5
# dc/dx = b * 2x  +  a * 3x^2  = 5x^4
# বাংলা: x দুই পথে (a ও b দিয়ে) c-এ পৌঁছেছে, তাই দুই পথের gradient যোগ হয়েছে
x = torch.tensor(2.0, requires_grad=True)
a = x ** 2
b = x ** 3
c = a * b
c.backward()
print('\nmulti-path autograd:', x.grad.item(), '| 5x^4 =', 5 * 2.0 ** 4)
