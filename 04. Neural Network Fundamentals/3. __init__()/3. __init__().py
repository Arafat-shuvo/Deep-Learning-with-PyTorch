"""
03. __init__()

Concept:
    __init__ runs ONCE when the model object is created.
    Define everything that has weights here: layers, parameters, buffers,
    and store hyperparameters (sizes, dropout rate).
    forward() runs on EVERY call and only describes how data flows.
"""
# বাংলা ব্যাখ্যা:
#   __init__ model object তৈরির সময় শুধু একবার চলে। weight আছে এমন সব কিছু (layer, parameter, buffer)
#   এখানেই বানাতে হয়, আর hyperparameter (size, dropout rate) এখানে মনে রাখা হয়।
#   forward() প্রতিবার ডাকলে চলে এবং শুধু ডেটা কীভাবে যাবে তা বলে।
import torch
import torch.nn as nn


# ---------- A configurable model built in __init__ ----------
# বাংলা: ইনপুট/হিডেন/আউটপুট সাইজ দিয়ে যেকোনো গভীরতার MLP বানানোর class
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, dropout=0.0):
        super().__init__()
        self.input_size = input_size                  # store hyperparameters
        self.output_size = output_size                # hyperparameter সংরক্ষণ

        sizes = [input_size] + list(hidden_sizes)     # ইনপুট + হিডেন সাইজের তালিকা
        layers = []
        for in_f, out_f in zip(sizes[:-1], sizes[1:]):    # প্রতি জোড়া পাশাপাশি সাইজে Linear layer
            layers.append(nn.Linear(in_f, out_f))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))    # dropout চাইলে যোগ হয়
        layers.append(nn.Linear(sizes[-1], output_size))   # শেষ layer (আউটপুট)
        self.net = nn.Sequential(*layers)             # সব layer একসাথে এক সিকোয়েন্সে

    def forward(self, x):
        return self.net(x)


small = MLP(input_size=10, hidden_sizes=[16], output_size=2)
big = MLP(input_size=10, hidden_sizes=[64, 32, 16], output_size=2, dropout=0.2)

for name, m in [('small', small), ('big', big)]:
    n_params = sum(p.numel() for p in m.parameters())      # মোট parameter সংখ্যা
    print('{:<6} parameters: {}'.format(name, n_params))
print('\nbig model:\n', big)


# ---------- Custom parameter and weight initialization ----------
# বাংলা: নিজস্ব learnable parameter (alpha) ও weight-এর শুরুর মান (initialization) ঠিক করা
class ScaledLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.alpha = nn.Parameter(torch.tensor(2.0))          # learnable scalar
                                                              # শেখার যোগ্য একটা সংখ্যা
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)               # Xavier পদ্ধতিতে weight-এর শুরুর মান
        nn.init.zeros_(self.fc.bias)                          # bias শুরুতে 0

    def forward(self, x):
        return self.alpha * self.fc(x)


layer = ScaledLinear(3, 2)
print('\nbias after init:', layer.fc.bias.data)
print('parameters:', [n for n, _ in layer.named_parameters()])


# ---------- __init__ runs once, forward runs every call ----------
# বাংলা: প্রমাণ: __init__ একবার, forward প্রতিবার ডাকলে চলে
class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        print('\n__init__ called')
        self.calls = 0
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        self.calls += 1                                       # কতবার ডাকা হলো গুনছি
        return self.fc(x)


c = Counter()
for _ in range(3):
    c(torch.randn(1, 2))
print('forward was called', c.calls, 'times')                 # 3 বার
