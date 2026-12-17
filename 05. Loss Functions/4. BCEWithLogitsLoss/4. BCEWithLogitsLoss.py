"""
04. BCEWithLogitsLoss

Concept:
    BCEWithLogitsLoss = sigmoid + BCE in ONE numerically stable step.
    - Input : raw model outputs (logits), no sigmoid in the model
    - Target: float tensor of 0 and 1 with the same shape as the logits
    It is more stable than Sigmoid followed by BCELoss and is the recommended choice.
    pos_weight lets you give more weight to the positive class (imbalanced data).
"""
# বাংলা ব্যাখ্যা:
#   BCEWithLogitsLoss = sigmoid + BCE, এক ধাপে এবং সংখ্যাগতভাবে নিরাপদ (stable)।
#   - ইনপুট: মডেলের কাঁচা আউটপুট (logits), মডেলে sigmoid দেওয়া যাবে না
#   - লক্ষ্য: 0/1 এর float tensor, logits-এর সমান shape
#   Sigmoid + BCELoss-এর চেয়ে ভালো, তাই এটাই সুপারিশকৃত।
#   pos_weight দিয়ে imbalanced ডেটায় positive ক্লাসকে বেশি গুরুত্ব দেওয়া যায়।
import torch
import torch.nn as nn

logits = torch.tensor([2.0, -1.0, 0.5, -3.0])         # কাঁচা আউটপুট (sigmoid প্রয়োগ হয়নি)
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

# ---------- Same value as Sigmoid + BCELoss ----------
probs = torch.sigmoid(logits)
print('BCEWithLogitsLoss     :', round(nn.BCEWithLogitsLoss()(logits, targets).item(), 6))
print('Sigmoid + BCELoss     :', round(nn.BCELoss()(probs, targets).item(), 6))      # একই ফল

# ---------- Stability with extreme logits ----------
# বাংলা: খুব বড় logit-এ BCEWithLogits সঠিক (200), কিন্তু Sigmoid+BCELoss ভুল ফল দেয় (clamp-এর কারণে)
big = torch.tensor([200.0, -200.0])
big_targets = torch.tensor([0.0, 1.0])                  # both predictions are completely wrong
print('\nlogits +-200, both wrong (true loss = 200)')
print('BCEWithLogitsLoss     :', nn.BCEWithLogitsLoss()(big, big_targets).item())
print('Sigmoid + BCELoss     :', nn.BCELoss()(torch.sigmoid(big), big_targets).item(), '(clamped, inaccurate)')

# ---------- Manual formula ----------
manual = -(targets * torch.log(probs) + (1 - targets) * torch.log(1 - probs)).mean()
print('\nmanual formula        :', round(manual.item(), 6))

# ---------- Predictions at inference time ----------
# বাংলা: পরীক্ষার সময় sigmoid দিয়ে সম্ভাব্যতা, তারপর 0.5-এর উপরে হলে ক্লাস 1
pred_probs = torch.sigmoid(logits)
pred_labels = (pred_probs > 0.5).float()
print('\nprobabilities:', [round(v, 3) for v in pred_probs.tolist()])
print('labels       :', pred_labels.tolist())

# ---------- pos_weight for imbalanced data ----------
# বাংলা: positive ক্লাস কম থাকলে তার ভুলকে ৩ গুণ গুরুত্ব দেওয়া
pw = torch.tensor([3.0])                                 # positives count 3 times more
weighted = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')(logits, targets)
manual_w = -(pw * targets * torch.log(probs) + (1 - targets) * torch.log(1 - probs))
print('\nweighted per sample :', [round(v, 4) for v in weighted.tolist()])
print('manual weighted     :', [round(v, 4) for v in manual_w.tolist()])

# ---------- Training a logistic regression ----------
# বাংলা: Logistic regression training: মডেলে শেষে Sigmoid নেই, loss-এ ভেতরেই আছে
torch.manual_seed(0)
X = torch.randn(200, 2)
y = ((X[:, 0] + X[:, 1]) > 0).float().unsqueeze(1)       # লক্ষ্য: x1 + x2 > 0 হলে 1

model = nn.Linear(2, 1)                                  # no Sigmoid here
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
for epoch in range(200):
    optimizer.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    accuracy = ((torch.sigmoid(model(X)) > 0.5).float() == y).float().mean()      # সঠিক পূর্বাভাসের হার
print('\nfinal loss: {:.4f} | accuracy: {:.1%}'.format(loss.item(), accuracy.item()))
