"""
05. Gradient Calculation

Concept:
    We compute gradients by hand (analytically) and with autograd, then compare.
    Model: y_pred = w * x + b,   Loss: MSE = mean((y_pred - y)^2)
        dL/dw = mean(2 * (y_pred - y) * x)
        dL/db = mean(2 * (y_pred - y))
"""
# বাংলা ব্যাখ্যা:
#   Gradient দুইভাবে হিসাব করা হয়েছে: হাতে (সূত্র দিয়ে) ও autograd দিয়ে, তারপর দুটো মিলিয়ে দেখা।
#   মডেল: y_pred = w * x + b, loss = MSE (গড় বর্গ ত্রুটি)
import torch

torch.manual_seed(0)                              # প্রতিবার একই random ডেটা পাওয়ার জন্য
X = torch.randn(20)                               # ২০টা random input
y_true = 3 * X + 2 + 0.1 * torch.randn(20)       # true w = 3, true b = 2
                                                  # আসল সম্পর্ক y = 3x + 2, সাথে সামান্য noise

w = torch.tensor(0.0, requires_grad=True)         # শুরুতে w = 0
b = torch.tensor(0.0, requires_grad=True)         # শুরুতে b = 0

# ---------- Autograd ----------
y_pred = w * X + b                                # পূর্বাভাস
y_pred_loss = None
loss = ((y_pred - y_true) ** 2).mean()            # MSE loss
loss.backward()                                   # autograd দিয়ে dL/dw, dL/db

# ---------- Manual formulas ----------
# বাংলা: সূত্র বসিয়ে হাতে gradient (এখানে tracking দরকার নেই, তাই no_grad)
with torch.no_grad():
    error = y_pred - y_true
    dw = (2 * error * X).mean()
    db = (2 * error).mean()

print('autograd dL/dw:', w.grad.item(), '| manual:', dw.item())
print('autograd dL/db:', b.grad.item(), '| manual:', db.item())
print('match:', torch.allclose(w.grad, dw) and torch.allclose(b.grad, db))   # দুটো মিললে True

# ---------- Gradient descent using the gradients ----------
# বাংলা: এই gradient দিয়ে w ও b আপডেট করে ১০০ ধাপে শেখা
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
lr = 0.1                                          # learning rate (শেখার পায়ের ধাপ)
for step in range(100):
    loss = ((w * X + b - y_true) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad                          # w = w - lr * gradient
        b -= lr * b.grad
    w.grad.zero_()                                # gradient শূন্য করা (না হলে জমা হতে থাকবে)
    b.grad.zero_()
    if step % 25 == 0:
        print('step {:3d} | loss {:.4f}'.format(step, loss.item()))      # ২৫ ধাপ পরপর loss দেখানো
print('learned w = {:.3f}, b = {:.3f} (true: 3, 2)'.format(w.item(), b.item()))   # 3 ও 2-এর কাছাকাছি আসা উচিত

# ---------- Numerical gradient check ----------
# gradcheck compares autograd with finite differences (needs float64)
# বাংলা: gradcheck autograd-এর ফলকে সংখ্যাগত (finite difference) ফলের সাথে মিলিয়ে দেখে; double precision লাগে
z = torch.randn(3, dtype=torch.double, requires_grad=True)
print('\ngradcheck passed:', torch.autograd.gradcheck(lambda t: (t ** 3).sum(), (z,)))
