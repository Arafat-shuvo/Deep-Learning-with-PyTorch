"""
05. forward()

Concept:
    forward() defines how input data flows through the layers to produce the output.
    You never call it directly. Write model(x), which runs forward() plus any hooks.
    Because PyTorch builds the graph dynamically, forward() can use normal Python
    control flow (if, for), skip connections and multiple inputs.
"""
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        print('  forward called with shape', tuple(x.shape))
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


net = Net()
x = torch.randn(3, 4)
print('net(x):')
out = net(x)
print('output shape:', tuple(out.shape))

# ---------- model(x) vs model.forward(x) ----------
calls = []
handle = net.register_forward_hook(lambda module, inp, output: calls.append('hook ran'))
net(x)
net.forward(x)
print('\nhook ran', len(calls), 'time(s): only net(x) triggers hooks, net.forward(x) skips them')
handle.remove()


# ---------- Skip (residual) connection ----------
class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.fc = nn.Linear(size, size)

    def forward(self, x):
        return x + torch.relu(self.fc(x))             # add the input back


print('\nresidual output shape:', tuple(ResidualBlock(6)(torch.randn(2, 6)).shape))


# ---------- Control flow and weight sharing ----------
class Repeat(nn.Module):
    def __init__(self, size, steps):
        super().__init__()
        self.fc = nn.Linear(size, size)
        self.steps = steps

    def forward(self, x):
        for _ in range(self.steps):                   # same layer used several times
            x = torch.tanh(self.fc(x))
        return x


rep = Repeat(5, steps=3)
print('Repeat parameters:', sum(p.numel() for p in rep.parameters()), '(one layer, used 3 times)')


# ---------- Multiple inputs ----------
class TwoInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 + 2, 1)

    def forward(self, a, b):
        return self.fc(torch.cat([a, b], dim=1))


print('two inputs output shape:', tuple(TwoInputs()(torch.randn(4, 3), torch.randn(4, 2)).shape))


# ---------- Behavior that depends on training mode ----------
class Noisy(nn.Module):
    def forward(self, x):
        if self.training:
            return x + 0.1 * torch.randn_like(x)      # noise only while training
        return x


noisy = Noisy()
t = torch.zeros(3)
print('\ntrain mode:', noisy(t))
noisy.eval()
print('eval mode :', noisy(t))
