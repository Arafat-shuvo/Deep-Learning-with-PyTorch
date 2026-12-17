"""
06. Loss Function Comparison

Quick guide:
    Task                          Last layer    Loss                 Target
    Regression                    Linear        MSELoss / L1Loss     float (N, ...)
    Regression with outliers      Linear        L1Loss / HuberLoss   float (N, ...)
    Binary / multi-label          Linear        BCEWithLogitsLoss    float, same shape
    Multi-class (one label)       Linear        CrossEntropyLoss     long (N,)
"""
# বাংলা ব্যাখ্যা:
#   বিভিন্ন loss function-এর তুলনা ও কোন কাজে কোনটা ব্যবহার করবেন তার সংক্ষিপ্ত নির্দেশিকা:
#   - Regression (পরিষ্কার ডেটা): MSELoss / L1Loss
#   - Regression (outlier আছে): L1Loss / HuberLoss
#   - Binary / multi-label: BCEWithLogitsLoss (float লক্ষ্য)
#   - Multi-class (একটা সঠিক ক্লাস): CrossEntropyLoss (long লক্ষ্য)
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- 1. Regression losses as a function of the error ----------
# বাংলা: একই ভুলে MSE, MAE ও Huber কত loss দেয় তার সারণি
errors = torch.tensor([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])
zeros = torch.zeros_like(errors)
print('{:>6} {:>8} {:>8} {:>8}'.format('error', 'MSE', 'MAE', 'Huber'))
for e, mse, mae, hub in zip(errors,
                            F.mse_loss(errors, zeros, reduction='none'),
                            F.l1_loss(errors, zeros, reduction='none'),
                            F.huber_loss(errors, zeros, reduction='none', delta=1.0)):
    print('{:>6.1f} {:>8.3f} {:>8.3f} {:>8.3f}'.format(e.item(), mse.item(), mae.item(), hub.item()))

# ---------- 2. Fitting a line when 10% of the data are outliers ----------
# বাংলা: ১০% ডেটা outlier হলে তিন loss দিয়ে রেখা ফিট করলে slope/intercept কেমন আসে দেখা
torch.manual_seed(0)
x = torch.linspace(-3, 3, 100).unsqueeze(1)
y = 2 * x + 1 + 0.1 * torch.randn(100, 1)                # true slope 2, intercept 1
y[::10] += 20                                             # every 10th point is an outlier
                                                          # প্রতি ১০ম বিন্দুতে 20 যোগ করে outlier বানানো

print('\nfit y = 2x + 1 with outliers')
for name, loss_fn in [('MSE', nn.MSELoss()), ('MAE', nn.L1Loss()), ('Huber', nn.HuberLoss(delta=1.0))]:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(500):
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    print('{:<6} slope = {:.3f}, intercept = {:.3f}'.format(name, model.weight.item(), model.bias.item()))
    # MAE ও Huber আসল মান (2, 1)-এর কাছাকাছি থাকে, MSE outlier-এ টানে সরে যায়

# ---------- 3. Binary: BCEWithLogits equals CrossEntropy with two classes ----------
# বাংলা: দুই ক্লাসের CrossEntropy (2 আউটপুট) = BCEWithLogits (1 আউটপুট, দুই logit-এর পার্থক্য)
logits2 = torch.tensor([[0.3, 1.2], [2.0, -0.5], [-1.0, 0.4]])    # (N, 2)
labels = torch.tensor([1, 0, 1])
ce = nn.CrossEntropyLoss()(logits2, labels)
z = logits2[:, 1] - logits2[:, 0]                                  # one logit for class 1
bce = nn.BCEWithLogitsLoss()(z, labels.float())
print('\nCrossEntropy (2 outputs)   :', round(ce.item(), 6))
print('BCEWithLogits (1 output)  :', round(bce.item(), 6))
print('equal:', torch.allclose(ce, bce))

# ---------- 4. The same predictions under different losses ----------
probs = torch.tensor([0.9, 0.1])
target = torch.tensor([1.0, 0.0])
print('\nprobabilities [0.9, 0.1], labels [1, 0]')
print('BCE :', round(nn.BCELoss()(probs, target).item(), 4))
print('MSE :', round(nn.MSELoss()(probs, target).item(), 4), '(works, but trains slower for classification)')

# ---------- 5. Quick rules ----------
# বাংলা: সংক্ষিপ্ত নিয়মসমূহ প্রিন্ট করা হলো
for line in [
    'Regression, clean data      -> MSELoss',
    'Regression, outliers        -> L1Loss or HuberLoss',
    'Two classes / multi-label   -> BCEWithLogitsLoss (raw logits, float targets)',
    'Many classes, one correct   -> CrossEntropyLoss (raw logits, long targets)',
    'Never put Softmax/Sigmoid before CrossEntropyLoss / BCEWithLogitsLoss',
]:
    print(line)
