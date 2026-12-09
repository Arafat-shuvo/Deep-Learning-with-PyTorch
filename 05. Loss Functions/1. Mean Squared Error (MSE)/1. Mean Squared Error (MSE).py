"""
01. Mean Squared Error (MSE)

Concept:
    MSE = mean((y_pred - y_true)^2)
    Used for regression. Squaring makes big errors count much more than small ones,
    so MSE is sensitive to outliers. RMSE = sqrt(MSE) has the same unit as the target.
    Gradient: dMSE/dy_pred = 2 * (y_pred - y_true) / N
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

y_true = torch.tensor([3.0, -0.5, 2.0, 7.0])
y_pred = torch.tensor([2.5, 0.0, 2.0, 8.0])

# ---------- Manual and built-in ----------
errors = y_pred - y_true                              # [-0.5, 0.5, 0.0, 1.0]
manual = (errors ** 2).mean()                         # (0.25 + 0.25 + 0 + 1) / 4 = 0.375
print('manual MSE      :', manual.item())
print('nn.MSELoss      :', nn.MSELoss()(y_pred, y_true).item())
print('F.mse_loss      :', F.mse_loss(y_pred, y_true).item())
print('RMSE            :', torch.sqrt(manual).item())

# ---------- Reduction options ----------
print('\nreduction=mean  :', nn.MSELoss(reduction='mean')(y_pred, y_true).item())
print('reduction=sum   :', nn.MSELoss(reduction='sum')(y_pred, y_true).item())
print('reduction=none  :', nn.MSELoss(reduction='none')(y_pred, y_true).tolist())

# ---------- Gradient ----------
pred = y_pred.clone().requires_grad_(True)
nn.MSELoss()(pred, y_true).backward()
manual_grad = 2 * (y_pred - y_true) / y_pred.numel()
print('\nautograd gradient:', pred.grad.tolist())
print('manual gradient  :', manual_grad.tolist())
print('match:', torch.allclose(pred.grad, manual_grad))

# ---------- Sensitivity to outliers ----------
true_vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
good = torch.tensor([1.1, 2.1, 2.9, 4.1, 5.1])
with_outlier = torch.tensor([1.1, 2.1, 2.9, 4.1, 50.0])
print('\nMSE without outlier:', round(F.mse_loss(good, true_vals).item(), 4))
print('MSE with one outlier:', round(F.mse_loss(with_outlier, true_vals).item(), 4))

# ---------- Use in training: fit y = 3x ----------
torch.manual_seed(0)
x = torch.randn(50, 1)
y = 3 * x + 0.1 * torch.randn(50, 1)
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()
for epoch in range(100):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
print('\nlearned weight: {:.3f} (true 3.0) | final loss: {:.4f}'.format(model.weight.item(), loss.item()))
