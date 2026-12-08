"""
09. Backpropagation Mathematics

Network: input x -> Linear(W1, b1) -> sigmoid -> Linear(W2, b2) -> output
Loss   : L = mean((z2 - y)^2)   (N = number of samples)

Forward:
    z1 = x W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 W2 + b2

Backward (chain rule, from the loss to the weights):
    dL/dz2 = 2 (z2 - y) / N
    dL/dW2 = a1^T  dL/dz2            dL/db2 = sum over samples of dL/dz2
    dL/da1 = dL/dz2  W2^T
    dL/dz1 = dL/da1 * a1 * (1 - a1)  (derivative of sigmoid)
    dL/dW1 = x^T  dL/dz1             dL/db1 = sum over samples of dL/dz1
"""
import torch

torch.manual_seed(0)
dt = torch.float64                                   # double precision for exact comparison

x = torch.randn(4, 3, dtype=dt)
y = torch.randn(4, 1, dtype=dt)
W1 = torch.randn(3, 5, dtype=dt, requires_grad=True)
b1 = torch.zeros(5, dtype=dt, requires_grad=True)
W2 = torch.randn(5, 1, dtype=dt, requires_grad=True)
b2 = torch.zeros(1, dtype=dt, requires_grad=True)

# ---------- Autograd ----------
z1 = x @ W1 + b1
a1 = torch.sigmoid(z1)
z2 = a1 @ W2 + b2
loss = ((z2 - y) ** 2).mean()
loss.backward()
print('loss:', loss.item())

# ---------- Manual backpropagation ----------
with torch.no_grad():
    N = x.shape[0]
    dz2 = 2 * (z2 - y) / N                           # (4, 1)
    dW2 = a1.T @ dz2                                 # (5, 1)
    db2 = dz2.sum(dim=0)                             # (1,)
    da1 = dz2 @ W2.T                                 # (4, 5)
    dz1 = da1 * a1 * (1 - a1)                        # (4, 5)
    dW1 = x.T @ dz1                                  # (3, 5)
    db1 = dz1.sum(dim=0)                             # (5,)

# ---------- Compare ----------
print()
for name, manual, auto in [('W2', dW2, W2.grad), ('b2', db2, b2.grad),
                           ('W1', dW1, W1.grad), ('b1', db1, b1.grad)]:
    print('{} gradient matches autograd: {}'.format(name, torch.allclose(manual, auto)))

# ---------- One gradient descent step with the manual gradients ----------
lr = 0.1
with torch.no_grad():
    new_W2 = W2 - lr * dW2
    new_loss = (((torch.sigmoid(x @ (W1 - lr * dW1) + (b1 - lr * db1))) @ new_W2
                 + (b2 - lr * db2) - y) ** 2).mean()
print('\nloss before step: {:.6f} | after step: {:.6f}'.format(loss.item(), new_loss.item()))
