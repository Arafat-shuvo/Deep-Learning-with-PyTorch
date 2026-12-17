"""
02. Mean Absolute Error (MAE)

Concept:
    MAE = mean(|y_pred - y_true|)      (nn.L1Loss in PyTorch)
    Used for regression. Every error counts in proportion to its size, so MAE is
    more robust to outliers than MSE.
    Gradient: sign(y_pred - y_true) / N  (its size does not depend on the error)
    Huber loss is a mix: quadratic for small errors, linear for large ones.
"""
# বাংলা ব্যাখ্যা:
#   MAE = |পূর্বাভাস - আসল মান|-এর গড় (PyTorch-এ nn.L1Loss)। প্রতিটা ভুল তার পরিমাণ অনুপাতে গুরুত্ব পায়,
#   তাই MSE-এর চেয়ে outlier-এর প্রতি কম সংবেদনশীল (অধিক robust)।
#   Huber loss হলো মিশ্র পদ্ধতি: ছোট ভুলে বর্গীয়, বড় ভুলে রৈখিক।
import torch
import torch.nn as nn
import torch.nn.functional as F

y_true = torch.tensor([3.0, -0.5, 2.0, 7.0])
y_pred = torch.tensor([2.5, 0.0, 2.0, 8.0])

# ---------- Manual and built-in ----------
manual = (y_pred - y_true).abs().mean()               # (0.5 + 0.5 + 0 + 1) / 4 = 0.5
print('manual MAE   :', manual.item())
print('nn.L1Loss    :', nn.L1Loss()(y_pred, y_true).item())
print('F.l1_loss    :', F.l1_loss(y_pred, y_true).item())
print('per sample   :', nn.L1Loss(reduction='none')(y_pred, y_true).tolist())      # প্রতিটা নমুনার আলাদা ভুল

# ---------- Gradient ----------
# বাংলা: MAE-এর gradient শুধু দিক (+1/-1) দেয়, ভুলের পরিমাণ নয়
pred = y_pred.clone().requires_grad_(True)
nn.L1Loss()(pred, y_true).backward()
manual_grad = torch.sign(y_pred - y_true) / y_pred.numel()
print('\nautograd gradient:', pred.grad.tolist())
print('manual gradient  :', manual_grad.tolist())       # zero error -> gradient 0
                                                        # ভুল শূন্য হলে gradient-ও 0

# ---------- MAE vs MSE with an outlier ----------
true_vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
with_outlier = torch.tensor([1.1, 2.1, 2.9, 4.1, 50.0])
print('\nMSE with outlier:', round(F.mse_loss(with_outlier, true_vals).item(), 2))
print('MAE with outlier:', round(F.l1_loss(with_outlier, true_vals).item(), 2))   # MAE অনেক কম বাড়ে

# Gradient pushed by the outlier (last element)
# বাংলা: outlier-এর কাছ থেকে কতটা টান (gradient) আসে: MSE-এ অনেক বেশি, MAE-এ সামান্য
for name, fn in [('MSE', F.mse_loss), ('MAE', F.l1_loss)]:
    p = with_outlier.clone().requires_grad_(True)
    fn(p, true_vals).backward()
    print('{} gradient on the outlier: {:.3f}'.format(name, p.grad[-1].item()))

# ---------- Huber loss (between MSE and MAE) ----------
delta = 1.0                                            # সীমারেখা: এর নিচে বর্গীয়, উপরে রৈখিক
err = with_outlier - true_vals
huber_manual = torch.where(err.abs() <= delta,
                           0.5 * err ** 2,
                           delta * (err.abs() - 0.5 * delta)).mean()
huber = nn.HuberLoss(delta=delta)(with_outlier, true_vals)
print('\nmanual Huber:', round(huber_manual.item(), 4), '| nn.HuberLoss:', round(huber.item(), 4))
print('SmoothL1Loss:', round(nn.SmoothL1Loss()(with_outlier, true_vals).item(), 4))

# ---------- Use in training ----------
# বাংলা: MAE loss দিয়ে Adam optimizer-এ training
torch.manual_seed(0)
x = torch.randn(50, 1)
y = 3 * x + 0.1 * torch.randn(50, 1)
model = nn.Linear(1, 1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
for epoch in range(300):
    optimizer.zero_grad()
    loss = nn.L1Loss()(model(x), y)
    loss.backward()
    optimizer.step()
print('\nlearned weight with MAE: {:.3f} (true 3.0)'.format(model.weight.item()))
