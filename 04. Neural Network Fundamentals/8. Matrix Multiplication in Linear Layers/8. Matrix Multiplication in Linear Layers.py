"""
08. Matrix Multiplication in Linear Layers

Concept:
    For a batch X with shape (N, in), weights W with shape (out, in), bias b with shape (out,):
        Y = X W^T + b          -> shape (N, out)
    One matrix multiplication computes every neuron for every sample at once.
    Element by element:  Y[n][o] = sum over i of X[n][i] * W[o][i]  + b[o]
"""
# বাংলা ব্যাখ্যা:
#   Nটা নমুনার batch X (N, in), weight W (out, in), bias b (out) হলে: Y = X W^T + b, আকৃতি (N, out)।
#   একটা matrix গুণেই সব নমুনার সব neuron-এর আউটপুট একসাথে হিসাব হয়ে যায়।
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
N, in_f, out_f = 4, 3, 2              # 4 নমুনা, 3 ইনপুট feature, 2 আউটপুট neuron
X = torch.randn(N, in_f)
W = torch.randn(out_f, in_f)
b = torch.randn(out_f)


# ---------- 1. Slow version with loops ----------
# বাংলা: সূত্রটা বোঝার জন্য তিনটা loop-এ ধীরগতির সংস্করণ: প্রতিটা নমুনা × প্রতিটা neuron × প্রতিটা ইনপুট
def linear_loops(X, W, b):
    n_samples, n_in = X.shape
    n_out = W.shape[0]
    out = torch.zeros(n_samples, n_out)
    for n in range(n_samples):
        for o in range(n_out):
            total = b[o]                                # শুরুতে bias
            for i in range(n_in):
                total = total + X[n, i] * W[o, i]       # প্রতিটা ইনপুট × weight যোগ করা
            out[n, o] = total
    return out


# ---------- 2. One matrix multiplication ----------
# বাংলা: একই কাজ কয়েকভাবে: loops, matmul, F.linear, nn.Linear
Y_loops = linear_loops(X, W, b)
Y_matmul = X @ W.T + b                                      # bias broadcasts: (N, out) + (out,)
Y_functional = F.linear(X, W, b)

layer = nn.Linear(in_f, out_f)
with torch.no_grad():
    layer.weight.copy_(W)                                   # layer-এ একই W ও b বসানো
    layer.bias.copy_(b)
Y_layer = layer(X)

print('output shape:', tuple(Y_matmul.shape))                # (4, 2)
print('loops    == matmul    :', torch.allclose(Y_loops, Y_matmul, atol=1e-6))
print('F.linear == matmul    :', torch.allclose(Y_functional, Y_matmul))
print('nn.Linear == matmul   :', torch.allclose(Y_layer, Y_matmul))     # চারটাই একই ফল দেয়

# ---------- 3. One sample is one row ----------
print('\nsample 0 alone:', (X[0] @ W.T + b).tolist())
print('row 0 of batch:', Y_matmul[0].tolist())                # batch-এর প্রথম row ও একই

# ---------- 4. Why W is transposed ----------
# W is stored as (out, in) so each ROW of W is one neuron.
# X (N, in) @ W^T (in, out) gives (N, out): the inner dimensions match.
# বাংলা: W জমা থাকে (out, in) আকারে, তাই প্রতিটা row একটা neuron। গুণ করতে transpose করলে ভেতরের মাত্রা মিলে যায়।
print('\nX', tuple(X.shape), '@ W^T', tuple(W.T.shape), '->', tuple((X @ W.T).shape))

# ---------- 5. Shapes through a multi-layer network ----------
# বাংলা: তিন layer-এর network-এ shape কীভাবে বদলায় (শেষ layer-এ activation নেই)
layers = [nn.Linear(10, 16), nn.Linear(16, 8), nn.Linear(8, 1)]
h = torch.randn(32, 10)
print('\ninput:', tuple(h.shape))
for i, lin in enumerate(layers, start=1):
    h = torch.relu(lin(h)) if i < len(layers) else lin(h)
    print('after layer {}: {}'.format(i, tuple(h.shape)))

# ---------- 6. Cost of a linear layer ----------
# বাংলা: একটা layer-এর খরচ: গুণ-যোগের সংখ্যা = batch × in × out
n, i, o = 32, 10, 16
print('\nmultiply-adds for one layer (batch {}, {} -> {}): {}'.format(n, i, o, n * i * o))
print('parameters:', i * o + o)
