"""
04. backward()

Concept:
    loss.backward() computes the gradient of loss with respect to every leaf tensor
    that has requires_grad=True and stores it in tensor.grad.
    - For a scalar output, call backward() directly.
    - For a non-scalar output, pass a gradient argument (vector-Jacobian product)
      or reduce the output to a scalar first (e.g. sum or mean).
"""
# বাংলা ব্যাখ্যা:
#   loss.backward() প্রতিটা requires_grad=True leaf tensor-এর সাপেক্ষে loss-এর gradient হিসাব করে
#   tensor.grad-এ জমা রাখে।
#   - আউটপুট একটা সংখ্যা (scalar) হলে সরাসরি backward() ডাকা যায়।
#   - আউটপুট একাধিক মানের হলে gradient আর্গুমেন্ট দিতে হয়, অথবা আগে sum/mean দিয়ে scalar করতে হয়।
import torch

# ---------- Scalar output ----------
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()                        # sum দিয়ে একটা scalar বানানো হলো
y.backward()
print('x.grad:', x.grad)                     # 2x = [2, 4, 6]

# ---------- Non-scalar output needs a gradient argument ----------
# বাংলা: নতুন graph বানানোর জন্য helper ফাংশন (কারণ একবার backward করলে graph মুছে যায়)
def fresh():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    return x, x ** 2

x, y = fresh()
try:
    y.backward()                          # y একাধিক মানের, তাই error আসবে
except RuntimeError as err:
    print('\nError:', err)

x, y = fresh()
y.backward(gradient=torch.ones_like(y))   # same as y.sum().backward()
                                          # সবগুলোর ওজন 1, তাই sum().backward()-এর সমান
print('\nwith ones   :', x.grad)

x, y = fresh()
y.backward(gradient=torch.tensor([1.0, 0.1, 0.01]))   # weights for each output
                                                      # প্রতিটা আউটপুটের আলাদা ওজন
print('with weights:', x.grad)              # weights * 2x = [2, 0.4, 0.06]

# ---------- backward() on a loss ----------
# বাংলা: আসল প্র্যাকটিসে loss-এর উপর backward() চালানো হয়
w = torch.tensor(2.0, requires_grad=True)
input_x, target = torch.tensor(3.0), torch.tensor(10.0)
loss = (w * input_x - target) ** 2        # (6 - 10)^2 = 16
loss.backward()
print('\nloss =', loss.item(), '| dloss/dw =', w.grad.item())   # 2 * (6 - 10) * 3 = -24

# ---------- Only leaf tensors keep .grad ----------
# বাংলা: শুধু leaf tensor-এ .grad জমা থাকে, মাঝের tensor-এ নয়
x = torch.tensor(2.0, requires_grad=True)
mid = x * 3
out = mid ** 2
out.backward()
print('\nleaf x.grad:', x.grad.item(), '| is_leaf mid:', mid.is_leaf)   # mid.grad would be None
