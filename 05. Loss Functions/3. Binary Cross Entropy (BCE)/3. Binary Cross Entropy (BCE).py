"""
03. Binary Cross Entropy (BCE)

Concept:
    BCE = -mean( y * log(p) + (1 - y) * log(1 - p) )
    Used for binary classification (two classes) and multi-label problems.
    - y is the true label, 0 or 1
    - p is the predicted probability of class 1, so it MUST be in [0, 1]
      (apply sigmoid to the model output first)
    Confident wrong predictions are punished very strongly.
"""
# বাংলা ব্যাখ্যা:
#   BCE দুই ক্লাসের (binary) classification ও multi-label সমস্যায় ব্যবহৃত হয়।
#   - y = আসল লেবেল (0 বা 1)
#   - p = class 1-এর সম্ভাব্যতা, অবশ্যই [0, 1]-এর মধ্যে হতে হবে (তাই আগে sigmoid দিতে হয়)
#   আত্মবিশ্বাসী কিন্তু ভুল পূর্বাভাসকে খুব কঠোর শাস্তি দেওয়া হয়।
import torch
import torch.nn as nn

y = torch.tensor([1.0, 0.0, 1.0, 0.0])                # আসল লেবেল
p = torch.tensor([0.9, 0.2, 0.6, 0.4])                # মডেলের সম্ভাব্যতা

# ---------- Manual and built-in ----------
manual = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()      # সূত্র বসিয়ে হাতে হিসাব
print('manual BCE :', round(manual.item(), 4))
print('nn.BCELoss :', round(nn.BCELoss()(p, y).item(), 4))
print('per sample :', [round(v, 4) for v in nn.BCELoss(reduction='none')(p, y).tolist()])

# ---------- Loss for different predictions when the true label is 1 ----------
# বাংলা: আসল লেবেল 1 হলে সম্ভাব্যতা কমে গেলে loss দ্রুত বাড়ে
print('\ntrue label = 1')
for prob in [0.99, 0.9, 0.5, 0.1, 0.01]:
    loss = nn.BCELoss()(torch.tensor([prob]), torch.tensor([1.0]))
    print('  predicted p = {:<5} -> loss = {:.4f}'.format(prob, loss.item()))

# ---------- Predictions must be probabilities ----------
# বাংলা: p [0, 1]-এর বাইরে (যেমন 1.5) হলে error আসে
try:
    nn.BCELoss()(torch.tensor([1.5]), torch.tensor([1.0]))
except (RuntimeError, ValueError) as err:
    print('\nProbability outside [0, 1]:', err)

# log(0) is clamped to -100 so the loss stays finite
# বাংলা: log(0) অসীম হতো, তাই PyTorch এটাকে -100-এ আটকে loss সীমাবদ্ধ রাখে
print('p = 0, y = 1 gives loss:', nn.BCELoss()(torch.tensor([0.0]), torch.tensor([1.0])).item())

# ---------- Using it with a model ----------
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())   # sigmoid outputs probabilities
                                                       # sigmoid সম্ভাব্যতা (0–1) সাবানোর জন্য
X = torch.randn(8, 2)
targets = (X.sum(dim=1, keepdim=True) > 0).float()     # targets must be float, same shape as output
                                                       # target float হতে হবে ও আউটপুটের সমান shape
probs = model(X)
print('\noutput shape:', tuple(probs.shape), '| target shape:', tuple(targets.shape))
print('loss:', round(nn.BCELoss()(probs, targets).item(), 4))

# ---------- Gradient with respect to the logit z (p = sigmoid(z)) ----------
# বাংলা: logit z-এর সাপেক্ষে gradient = (p - y) / N, সুন্দর সরল সূত্র
z = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
target = torch.tensor([1.0, 0.0, 1.0])
prob = torch.sigmoid(z)
nn.BCELoss()(prob, target).backward()
print('\nautograd dL/dz:', [round(v, 4) for v in z.grad.tolist()])
print('(p - y) / N   :', [round(v, 4) for v in ((prob - target) / 3).tolist()])
