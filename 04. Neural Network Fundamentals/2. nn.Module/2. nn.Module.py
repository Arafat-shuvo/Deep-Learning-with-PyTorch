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
# বাংলা ব্যাখ্যা:
#   nn.Module হলো PyTorch-এর সব layer ও model-এর মূল (base) class। এটা স্বয়ংক্রিয়ভাবে:
#   - __init__-এ assign করা layer ও parameter নিবন্ধন (register) করে
#   - parameters() ও state_dict() দিয়ে সব parameter একত্র করে দেয়
#   - train()/eval(), .to(device), save/load সাপোর্ট করে
#   - model(x) লিখলে forward() চালায়
import torch
import torch.nn as nn


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()                  # আগে parent (nn.Module)-এর সেটআপ চালানো
        self.fc1 = nn.Linear(4, 8)          # 4 ইনপুট → 8 neuron
        self.relu = nn.ReLU()               # activation function
        self.fc2 = nn.Linear(8, 3)          # 8 → 3 আউটপুট

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))    # ডেটার পথ: fc1 → ReLU → fc2


model = SimpleNet()
print(model)                                # model-এর গঠন দেখায়

# ---------- Inspecting the model ----------
# বাংলা: মডেলের ভেতরের তথ্য দেখা
print('\nParameters:')
for name, p in model.named_parameters():
    print('  {:<12} shape={}'.format(name, tuple(p.shape)))

total = sum(p.numel() for p in model.parameters())
print('total parameters:', total)                     # (4*8+8) + (8*3+3) = 67
print('state_dict keys :', list(model.state_dict().keys()))   # সংরক্ষণযোগ্য মানের নাম
print('child modules   :', [name for name, _ in model.named_children()])

# ---------- Calling the model ----------
x = torch.randn(2, 4)                                 # 2 টা নমুনা, প্রতিটার 4 feature
out = model(x)                                        # calls forward()
print('\ninput', tuple(x.shape), '-> output', tuple(out.shape))

# ---------- train / eval modes ----------
# বাংলা: train mode ও eval mode-এ Dropout/BatchNorm-এর আচরণ আলাদা হয়
print('\ntraining mode:', model.training)
model.eval()
print('after eval():', model.training)
model.train()

# ---------- Same model with nn.Sequential ----------
# বাংলা: সরল সিকোয়েন্স হলে nn.Sequential দিয়ে কম কোডেই একই model বানানো যায়
seq = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
print('\nSequential output shape:', tuple(seq(x).shape))


# ---------- What gets registered and what does not ----------
# বাংলা: কোন জিনিস নিবন্ধিত (registered) হয়, কোনটা হয় না
class Registration(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))                    # registered parameter
                                                                    # শেখার যোগ্য parameter, নিবন্ধিত হয়
        self.plain = torch.ones(1)                                  # NOT registered
                                                                    # সাধারণ tensor, নিবন্ধিত হয় না
        self.wrong = [nn.Linear(2, 2), nn.Linear(2, 2)]             # NOT registered (plain list)
                                                                    # সাধারণ list-এর ভেতরের layer নিবন্ধিত হয় না (ভুল!)
        self.right = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])  # registered
                                                                    # ModuleList ব্যবহার করলে নিবন্ধিত হয় (সঠিক)
        self.register_buffer('running', torch.zeros(1))             # saved, but not trained
                                                                    # buffer: save হয়, কিন্তু optimizer শেখায় না


reg = Registration()
print('\nregistered parameters:', [n for n, _ in reg.named_parameters()])
print('registered buffers   :', [n for n, _ in reg.named_buffers()])
print('Use nn.ModuleList, not a plain Python list, for lists of layers.')
