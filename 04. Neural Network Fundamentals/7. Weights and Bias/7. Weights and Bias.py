"""
07. Weights and Bias

Concept:
    Weights control how strongly each input affects the output.
    The bias shifts the output up or down (it is the output when all inputs are 0).
    Both are learnable parameters, so training changes them to reduce the loss.
"""
import math

import torch
import torch.nn as nn

# ---------- Inspect ----------
layer = nn.Linear(2, 1)
print('random weight:', layer.weight.data)
print('random bias  :', layer.bias.data)
print('requires_grad:', layer.weight.requires_grad, layer.bias.requires_grad)

# ---------- Set values by hand ----------
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[2.0, -1.0]]))
    layer.bias.fill_(0.5)

x = torch.tensor([[1.0, 3.0]])
print('\noutput:', layer(x).item(), '(2*1 - 1*3 + 0.5 = -0.5)')
print('output for x = 0:', layer(torch.zeros(1, 2)).item(), '(equals the bias)')

# ---------- Default initialization ----------
big = nn.Linear(100, 50)
bound = 1 / math.sqrt(100)
print('\ndefault init range: +-{:.2f} | max |weight| = {:.3f}'.format(bound, big.weight.abs().max().item()))

# ---------- Initialization methods ----------
w = torch.empty(200, 100)
nn.init.xavier_uniform_(w)
print('\nxavier_uniform std :', round(w.std().item(), 4))
nn.init.kaiming_normal_(w, nonlinearity='relu')
print('kaiming_normal std :', round(w.std().item(), 4), '(about sqrt(2/100) = 0.1414)')
nn.init.normal_(w, mean=0.0, std=0.01)
print('normal(0, 0.01) std :', round(w.std().item(), 4))
nn.init.zeros_(w)
print('zeros max          :', w.abs().max().item())


# ---------- Apply one init rule to a whole model ----------
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        nn.init.zeros_(m.bias)


model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
model.apply(init_weights)
print('\nbias after apply():', model[0].bias.data)

# ---------- Training learns the weights and bias ----------
torch.manual_seed(0)
X = torch.randn(64, 2)
y = X @ torch.tensor([[2.0], [-1.0]]) + 0.5                 # true weights [2, -1], bias 0.5

layer = nn.Linear(2, 1)
optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
loss_fn = nn.MSELoss()
for epoch in range(300):
    optimizer.zero_grad()
    loss = loss_fn(layer(X), y)
    loss.backward()
    optimizer.step()

print('\nlearned weights:', layer.weight.data.flatten().tolist(), '(true: [2, -1])')
print('learned bias   :', layer.bias.data.item(), '(true: 0.5)')
print('final loss     :', round(loss.item(), 8))
