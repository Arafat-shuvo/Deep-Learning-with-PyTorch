"""
06. nn.Linear

Concept:
    nn.Linear(in_features, out_features) applies an affine transformation:
        y = x W^T + b
    - weight W has shape (out_features, in_features)
    - bias   b has shape (out_features,)
    - parameters = in_features * out_features + out_features
"""
# বাংলা ব্যাখ্যা:
#   nn.Linear একটা রৈখিক (affine) রূপান্তর করে: y = x W^T + b
#   - weight-এর shape (out, in), bias-এর shape (out,)
#   - মোট parameter = in × out + out
import torch
import torch.nn as nn

layer = nn.Linear(in_features=3, out_features=2)            # 3 ইনপুট → 2 আউটপুট
print('weight shape:', tuple(layer.weight.shape))          # (2, 3)
print('bias shape  :', tuple(layer.bias.shape))            # (2,)
print('parameters  :', sum(p.numel() for p in layer.parameters()), '(3*2 + 2 = 8)')

# ---------- Forward pass equals the formula ----------
# বাংলা: layer-এর আউটপুট সূত্র x @ W^T + b-এর সাথে হুবহু মিলে যায়
x = torch.randn(5, 3)                                       # 5 samples, 3 features
y = layer(x)
manual = x @ layer.weight.T + layer.bias                    # হাতে সূত্র বসিয়ে
print('\noutput shape:', tuple(y.shape))                     # (5, 2)
print('matches x @ W^T + b:', torch.allclose(y, manual))

# ---------- Without bias ----------
no_bias = nn.Linear(3, 2, bias=False)                       # bias ছাড়া layer
print('\nbias is None:', no_bias.bias is None)

# ---------- Extra input dimensions ----------
# The layer acts on the last dimension only.
# বাংলা: layer শুধু শেষ dimension-এ কাজ করে, আগের dimension-গুলো যেমন তেমন থাকে
x_seq = torch.randn(4, 10, 3)                               # (batch, time, features)
print('(4, 10, 3) ->', tuple(layer(x_seq).shape))           # (4, 10, 2)
print('single sample (3,) ->', tuple(layer(torch.randn(3)).shape))   # (2,)

# ---------- Wrong input size ----------
# বাংলা: ইনপুট feature সংখ্যা (4) layer-এর আশা (3) থেকে আলাদা হলে error
try:
    layer(torch.randn(5, 4))
except RuntimeError as err:
    print('\nWrong feature count:', err)

# ---------- Data type ----------
double_layer = nn.Linear(3, 2, dtype=torch.float64)         # layer-এর dtype নিজে ঠিক করা
print('\ndouble layer output dtype:', double_layer(torch.randn(1, 3, dtype=torch.float64)).dtype)

# ---------- Why we need activation functions ----------
# Two linear layers with nothing in between collapse into ONE linear layer.
# বাংলা: দুটো linear layer-এর মাঝে activation না থাকলে সেটা আসলে একটা linear layer-এর সমান,
#        তাই non-linearity আনতে activation function দরকার
l1, l2 = nn.Linear(3, 4), nn.Linear(4, 2)
x = torch.randn(6, 3)
two_layers = l2(l1(x))
W = l2.weight @ l1.weight                                   # (2, 4) @ (4, 3) = (2, 3)
b = l2.weight @ l1.bias + l2.bias
one_layer = x @ W.T + b                                     # একটা layer-এ সমন্বিত W ও b দিয়ে হিসাব
print('\ntwo stacked linear layers equal one linear layer:', torch.allclose(two_layers, one_layer, atol=1e-6))
