"""
09. Activation Functions

Concept:
    Activation functions add non-linearity. Without them, a stack of linear layers
    is still just one linear layer.

    ReLU       : max(0, x)                       range [0, inf)
    Leaky ReLU : x if x > 0 else 0.01 * x        range (-inf, inf)
    Sigmoid    : 1 / (1 + e^-x)                  range (0, 1)
    Tanh       : (e^x - e^-x) / (e^x + e^-x)     range (-1, 1)
    Softmax    : e^xi / sum_j e^xj               outputs sum to 1
"""
# বাংলা ব্যাখ্যা:
#   Activation function network-এ non-linearity (অ-রেখিকতা) আনে। এটা না থাকলে অনেক linear layer
#   শেষ পর্যন্ত একটা linear layer-এর মতোই কাজ করে।
#   ReLU: ঋণাত্বককে 0 করে দেয় | Leaky ReLU: ঋণাত্বকের জন্য সামান্য ঢাল রাখে
#   Sigmoid: মান (0, 1)-এর মধ্যে আনে | Tanh: মান (-1, 1)-এর মধ্যে আনে
#   Softmax: সব আউটপুটের যোগফল 1 করে সম্ভাব্যতার মতো করে দেয়
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])      # পরীক্ষার জন্য ইনপুট মান


def show(name, t):
    print('{:<14}'.format(name), [round(v, 4) for v in t.tolist()])    # মানগুলো 4 দশমিকে গোল করে দেখায়


show('x', x)

# ---------- ReLU ----------
show('relu manual', torch.clamp(x, min=0))                    # হাতে: ০ এর নিচে গেলে 0
show('nn.ReLU', nn.ReLU()(x))

# ---------- Leaky ReLU ----------
show('leaky manual', torch.where(x > 0, x, 0.01 * x))
show('nn.LeakyReLU', nn.LeakyReLU(negative_slope=0.01)(x))

# ---------- Sigmoid ----------
show('sigmoid manual', 1 / (1 + torch.exp(-x)))
show('torch.sigmoid', torch.sigmoid(x))

# ---------- Tanh ----------
show('tanh manual', (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x)))
show('torch.tanh', torch.tanh(x))

# ---------- Softmax ----------
# বাংলা: logits (কাঁচা মান) কে সম্ভাব্যতায় রূপান্তর, যার যোগফল 1
logits = torch.tensor([2.0, 1.0, 0.1])
manual = torch.exp(logits) / torch.exp(logits).sum()
show('softmax manual', manual)
show('torch.softmax', torch.softmax(logits, dim=0))
print('softmax sums to:', manual.sum().item())

# Numerical stability: subtract the max before exp
# বাংলা: বড় মানে exp করলে overflow (nan) হয়; আগে সর্বোচ্চ মান বিয়োগ করলে নিরাপদ (stable) হয়
big = torch.tensor([1000.0, 1001.0, 1002.0])
naive = torch.exp(big) / torch.exp(big).sum()
stable = torch.exp(big - big.max()) / torch.exp(big - big.max()).sum()
print('\nnaive softmax on large logits :', naive.tolist())          # nan
print('stable softmax                :', [round(v, 4) for v in stable.tolist()])
print('torch.softmax (is stable)     :', [round(v, 4) for v in torch.softmax(big, dim=0).tolist()])

# Softmax on a batch: choose the dimension that sums to 1
# বাংলা: batch-এ dim=1 দিলে প্রতিটা row-এর যোগফল 1 হয়
batch = torch.randn(3, 4)
print('\nrow sums (dim=1):', F.softmax(batch, dim=1).sum(dim=1).tolist())

# ---------- Gradients of each activation ----------
print('\nGradients at x = [-3 ... 3]:')
for name, fn in [('relu', torch.relu),
                 ('leaky_relu', lambda t: F.leaky_relu(t, 0.01)),
                 ('sigmoid', torch.sigmoid),
                 ('tanh', torch.tanh)]:
    xg = x.clone().requires_grad_(True)
    fn(xg).sum().backward()
    show(name, xg.grad)
# ReLU has gradient 0 for x <= 0 (a neuron stuck there is called a dead ReLU).
# Leaky ReLU keeps a small gradient. Sigmoid and tanh flatten out for large |x|
# (vanishing gradients). Sigmoid gradient = s(1 - s), tanh gradient = 1 - tanh^2.
# বাংলা: x ≤ 0 হলে ReLU-এর gradient 0 (আটকে থাকা neuron-কে dead ReLU বলে)।
#        Leaky ReLU সামান্য gradient রাখে। Sigmoid/tanh বড় |x|-এ সমতল হয়ে যায়, ফলে gradient প্রায় 0 (vanishing gradient)।

# ---------- In a network ----------
model = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 3),
)
out = model(torch.randn(2, 4))
print('\nraw logits:', out.detach())                      # কাঁচা আউটপুট (logits)
print('probabilities:', torch.softmax(out, dim=1).detach())    # softmax দিয়ে সম্ভাব্যতা
# With nn.CrossEntropyLoss, feed raw logits: it applies log-softmax internally,
# so do not add nn.Softmax as the last layer when training.
# বাংলা: nn.CrossEntropyLoss-এর সাথে কাঁচা logits দিন, কারণ এটা ভেতরেই log-softmax করে। তাই training-এ শেষ layer-এ Softmax রাখবেন না।
