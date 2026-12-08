"""
02. nn.Module

Concept:
    nn.Module is the base class of every layer and model in PyTorch.
    It automatically:
    - registers layers and parameters assigned in __init__
    - collects them with parameters() and state_dict()
    - supports train()/eval(), .to(device), saving and loading
    - calls forward() when you write model(x)
"""
import torch
import torch.nn as nn


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


model = SimpleNet()
print(model)

# ---------- Inspecting the model ----------
print('\nParameters:')
for name, p in model.named_parameters():
    print('  {:<12} shape={}'.format(name, tuple(p.shape)))

total = sum(p.numel() for p in model.parameters())
print('total parameters:', total)                     # (4*8+8) + (8*3+3) = 67
print('state_dict keys :', list(model.state_dict().keys()))
print('child modules   :', [name for name, _ in model.named_children()])

# ---------- Calling the model ----------
x = torch.randn(2, 4)
out = model(x)                                        # calls forward()
print('\ninput', tuple(x.shape), '-> output', tuple(out.shape))

# ---------- train / eval modes ----------
print('\ntraining mode:', model.training)
model.eval()
print('after eval():', model.training)
model.train()

# ---------- Same model with nn.Sequential ----------
seq = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
print('\nSequential output shape:', tuple(seq(x).shape))


# ---------- What gets registered and what does not ----------
class Registration(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))                    # registered parameter
        self.plain = torch.ones(1)                                  # NOT registered
        self.wrong = [nn.Linear(2, 2), nn.Linear(2, 2)]             # NOT registered (plain list)
        self.right = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])  # registered
        self.register_buffer('running', torch.zeros(1))             # saved, but not trained


reg = Registration()
print('\nregistered parameters:', [n for n, _ in reg.named_parameters()])
print('registered buffers   :', [n for n, _ in reg.named_buffers()])
print('Use nn.ModuleList, not a plain Python list, for lists of layers.')
