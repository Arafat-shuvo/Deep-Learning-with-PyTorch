"""
03. __init__()

Concept:
    __init__ runs ONCE when the model object is created.
    Define everything that has weights here: layers, parameters, buffers,
    and store hyperparameters (sizes, dropout rate).
    forward() runs on EVERY call and only describes how data flows.
"""
import torch
import torch.nn as nn


# ---------- A configurable model built in __init__ ----------
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, dropout=0.0):
        super().__init__()
        self.input_size = input_size                  # store hyperparameters
        self.output_size = output_size

        sizes = [input_size] + list(hidden_sizes)
        layers = []
        for in_f, out_f in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(in_f, out_f))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(sizes[-1], output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


small = MLP(input_size=10, hidden_sizes=[16], output_size=2)
big = MLP(input_size=10, hidden_sizes=[64, 32, 16], output_size=2, dropout=0.2)

for name, m in [('small', small), ('big', big)]:
    n_params = sum(p.numel() for p in m.parameters())
    print('{:<6} parameters: {}'.format(name, n_params))
print('\nbig model:\n', big)


# ---------- Custom parameter and weight initialization ----------
class ScaledLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.alpha = nn.Parameter(torch.tensor(2.0))          # learnable scalar
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.alpha * self.fc(x)


layer = ScaledLinear(3, 2)
print('\nbias after init:', layer.fc.bias.data)
print('parameters:', [n for n, _ in layer.named_parameters()])


# ---------- __init__ runs once, forward runs every call ----------
class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        print('\n__init__ called')
        self.calls = 0
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        self.calls += 1
        return self.fc(x)


c = Counter()
for _ in range(3):
    c(torch.randn(1, 2))
print('forward was called', c.calls, 'times')
