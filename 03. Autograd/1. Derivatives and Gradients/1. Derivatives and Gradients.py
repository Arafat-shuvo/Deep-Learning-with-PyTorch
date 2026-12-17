"""
01. Derivatives and Gradients

Concept:
    The derivative tells how fast a function changes when its input changes a little.
        f'(x) = lim (h -> 0) of [f(x + h) - f(x)] / h
    The gradient is the vector of partial derivatives of a function with several inputs.
    In deep learning we use gradients of the loss to update the weights.
"""
# বাংলা ব্যাখ্যা:
#   Derivative (অবকলজ) বলে input সামান্য বদলালে function-এর মান কত দ্রুত বদলায়।
#   Gradient হলো একাধিক input-এর function-এর partial derivative-গুলোর vector।
#   Deep learning-এ loss-এর gradient দিয়ে weight আপডেট করা হয়।
import math

import torch

# ---------- 1. Derivative as a limit (numerical) ----------
# বাংলা: সংজ্ঞা অনুযায়ী হাতে হিসাব: h খুব ছোট ধরে (f(x+h) - f(x)) / h বের করা
def f(x):
    return x ** 2

x0, h = 3.0, 1e-5
numeric = (f(x0 + h) - f(x0)) / h
print('Numerical derivative of x^2 at x=3:', round(numeric, 4))      # about 6
                                                                     # প্রায় 6 (কারণ d(x²)/dx = 2x = 6)

# ---------- 2. The same derivative with autograd ----------
# বাংলা: একই হিসাব autograd নিজে সরাসরি নিখুঁতভাবে করে দেয়
x = torch.tensor(3.0, requires_grad=True)     # requires_grad=True: gradient হিসাব করা হবে
y = x ** 2
y.backward()                                  # dy/dx হিসাব করে x.grad-এ রাখে
print('Autograd derivative              :', x.grad.item())           # 6.0 (formula: 2x)

# ---------- 3. Common derivatives: autograd vs formula at x = 2 ----------
# বাংলা: কয়েকটি পরিচিত function-এর অবকলজ autograd ও সূত্র দিয়ে মিলিয়ে দেখার জন্য dictionary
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
    # autograd ও সূত্রের ফল পাশাপাশি দেখায়, দুটো মিলে যাওয়া উচিত

# ---------- 4. Partial derivatives (gradient) ----------
# f(x, y) = x^2 + 3xy  ->  df/dx = 2x + 3y,  df/dy = 3x
# বাংলা: Partial derivative মানে অন্য input স্থির রেখে একটা input-এর সাপেক্ষে অবকলজ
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
                                             # gradient ফেরত দেয়, v.grad-এ জমা রাখে না
print('\nGradient of sum(v^2):', grad)       # 2 * v = [2, 4, 6]

# The gradient points in the direction of steepest increase.
# Gradient descent moves the opposite way: w = w - lr * grad
# বাংলা: Gradient সবচেয়ে দ্রুত বাড়ার দিক দেখায়; Gradient descent উল্টো দিকে যায় (loss কমাতে)।
#   সূত্র: w = w - lr * grad  (lr = learning rate)
