"""
11. Model Evaluation

Concept:
    After training, evaluate ONCE on the held-out test set.
    Accuracy alone can hide problems, so look at:
    - confusion matrix (rows = true class, columns = predicted class)
    - precision = TP / (TP + FP)      recall = TP / (TP + FN)      F1 = 2PR / (P + R)
    - ROC-AUC for binary problems
    - for regression: MAE, RMSE, R^2
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Train a quick model on imbalanced data ----------
torch.manual_seed(0)


def make(n):
    X = torch.randn(n, 2)
    y = ((X ** 2).sum(dim=1) > 3.0).long()                    # class 1 is rarer
    return X, y


X_train, y_train = make(2000)
X_test, y_test = make(1000)

model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
for _ in range(300):
    optimizer.zero_grad()
    F.cross_entropy(model(X_train), y_train).backward()
    optimizer.step()

# ---------- Predictions on the test set ----------
model.eval()
with torch.no_grad():
    logits = model(X_test)
probs = F.softmax(logits, dim=1)
preds = logits.argmax(dim=1)

# ---------- Accuracy ----------
accuracy = (preds == y_test).float().mean().item()
baseline = (y_test == 0).float().mean().item()
print('accuracy: {:.3f} | always predicting class 0 would give {:.3f}'.format(accuracy, baseline))


# ---------- Confusion matrix ----------
def confusion_matrix(preds, targets, num_classes):
    index = targets * num_classes + preds
    return torch.bincount(index, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


cm = confusion_matrix(preds, y_test, 2)
print('\nconfusion matrix (rows true, columns predicted):\n', cm)

# ---------- Precision, recall, F1 per class ----------
tp = cm.diag().float()
precision = tp / cm.sum(dim=0).clamp(min=1)                  # divide by predicted counts
recall = tp / cm.sum(dim=1).clamp(min=1)                     # divide by true counts
f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
for c in range(2):
    print('class {} | precision {:.3f} | recall {:.3f} | F1 {:.3f}'.format(c, precision[c], recall[c], f1[c]))
print('macro F1: {:.3f}'.format(f1.mean().item()))


# ---------- ROC-AUC (binary) ----------
def roc_auc(scores, targets):
    ranks = scores.argsort().argsort().float() + 1            # ranks start at 1 (ties ignored)
    pos = targets == 1
    n_pos, n_neg = pos.sum().item(), (~pos).sum().item()
    return ((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


print('\nROC-AUC: {:.3f}'.format(roc_auc(probs[:, 1], y_test)))

# ---------- Choosing a threshold ----------
for threshold in [0.3, 0.5, 0.7]:
    pred_t = (probs[:, 1] > threshold).long()
    cm_t = confusion_matrix(pred_t, y_test, 2)
    p = cm_t[1, 1].item() / max(cm_t[:, 1].sum().item(), 1)
    r = cm_t[1, 1].item() / max(cm_t[1].sum().item(), 1)
    print('threshold {} -> precision {:.3f}, recall {:.3f}'.format(threshold, p, r))


# ---------- Top-k accuracy (many classes) ----------
def topk_accuracy(logits, targets, k):
    top = logits.topk(k, dim=1).indices
    return (top == targets.unsqueeze(1)).any(dim=1).float().mean().item()


random_logits = torch.randn(1000, 5)
random_targets = torch.randint(0, 5, (1000,))
print('\nrandom 5-class guesses: top-1 {:.2f}, top-2 {:.2f} (expected about 0.20 and 0.40)'.format(
    topk_accuracy(random_logits, random_targets, 1), topk_accuracy(random_logits, random_targets, 2)))

# ---------- Regression metrics ----------
y_true = torch.tensor([3.0, -0.5, 2.0, 7.0])
y_pred = torch.tensor([2.5, 0.0, 2.0, 8.0])
mae = (y_pred - y_true).abs().mean()
rmse = ((y_pred - y_true) ** 2).mean().sqrt()
r2 = 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()
print('\nregression -> MAE {:.3f} | RMSE {:.3f} | R2 {:.3f}'.format(mae, rmse, r2))
