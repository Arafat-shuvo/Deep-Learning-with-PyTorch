"""
04. BCEWithLogitsLoss

Concept:
    BCEWithLogitsLoss = sigmoid + BCE in ONE numerically stable step.
    - Input : raw model outputs (logits), no sigmoid in the model
    - Target: float tensor of 0 and 1 with the same shape as the logits
    It is more stable than Sigmoid followed by BCELoss and is the recommended choice.
    pos_weight lets you give more weight to the positive class (imbalanced data).
"""
import torch
import torch.nn as nn

logits = torch.tensor([2.0, -1.0, 0.5, -3.0])
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

# ---------- Same value as Sigmoid + BCELoss ----------
probs = torch.sigmoid(logits)
print('BCEWithLogitsLoss     :', round(nn.BCEWithLogitsLoss()(logits, targets).item(), 6))
print('Sigmoid + BCELoss     :', round(nn.BCELoss()(probs, targets).item(), 6))

# ---------- Stability with extreme logits ----------
big = torch.tensor([200.0, -200.0])
big_targets = torch.tensor([0.0, 1.0])                  # both predictions are completely wrong
print('\nlogits +-200, both wrong (true loss = 200)')
print('BCEWithLogitsLoss     :', nn.BCEWithLogitsLoss()(big, big_targets).item())
print('Sigmoid + BCELoss     :', nn.BCELoss()(torch.sigmoid(big), big_targets).item(), '(clamped, inaccurate)')

# ---------- Manual formula ----------
manual = -(targets * torch.log(probs) + (1 - targets) * torch.log(1 - probs)).mean()
print('\nmanual formula        :', round(manual.item(), 6))

# ---------- Predictions at inference time ----------
pred_probs = torch.sigmoid(logits)
pred_labels = (pred_probs > 0.5).float()
print('\nprobabilities:', [round(v, 3) for v in pred_probs.tolist()])
print('labels       :', pred_labels.tolist())

# ---------- pos_weight for imbalanced data ----------
pw = torch.tensor([3.0])                                 # positives count 3 times more
weighted = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')(logits, targets)
manual_w = -(pw * targets * torch.log(probs) + (1 - targets) * torch.log(1 - probs))
print('\nweighted per sample :', [round(v, 4) for v in weighted.tolist()])
print('manual weighted     :', [round(v, 4) for v in manual_w.tolist()])

# ---------- Training a logistic regression ----------
torch.manual_seed(0)
X = torch.randn(200, 2)
y = ((X[:, 0] + X[:, 1]) > 0).float().unsqueeze(1)

model = nn.Linear(2, 1)                                  # no Sigmoid here
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
for epoch in range(200):
    optimizer.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    accuracy = ((torch.sigmoid(model(X)) > 0.5).float() == y).float().mean()
print('\nfinal loss: {:.4f} | accuracy: {:.1%}'.format(loss.item(), accuracy.item()))
