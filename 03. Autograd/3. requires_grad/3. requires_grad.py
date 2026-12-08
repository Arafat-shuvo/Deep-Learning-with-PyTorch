"""
03. requires_grad

Concept:
    requires_grad=True tells PyTorch to track operations on a tensor so that
    gradients can be computed for it. Weights need it, input data usually does not.
    Any result computed from a tracked tensor is also tracked.
"""
import torch
import torch.nn as nn

# ---------- Default is False ----------
a = torch.tensor([1.0, 2.0])
print('default requires_grad:', a.requires_grad)

b = torch.tensor([1.0, 2.0], requires_grad=True)
print('set at creation     :', b.requires_grad)

a.requires_grad_(True)                        # change it in place later
print('after requires_grad_():', a.requires_grad)

# ---------- It spreads to results ----------
c = b * 2
print('\nresult requires_grad:', c.requires_grad, '| is_leaf:', c.is_leaf)
print('grad_fn:', c.grad_fn)

const = torch.tensor([5.0, 5.0])              # does not require grad
print('mix with a plain tensor:', (b + const).requires_grad)

# ---------- Only floating point tensors can require gradients ----------
try:
    torch.tensor([1, 2, 3], requires_grad=True)
except RuntimeError as err:
    print('\nInteger tensor error:', err)

# ---------- Model parameters require grad by default ----------
model = nn.Linear(3, 2)
for name, p in model.named_parameters():
    print(name, '-> requires_grad =', p.requires_grad)

# ---------- Freezing parameters (used in transfer learning) ----------
for p in model.parameters():
    p.requires_grad_(False)
print('\nafter freezing:', [p.requires_grad for p in model.parameters()])

model.bias.requires_grad_(True)               # unfreeze only the bias
print('only bias trainable:', [(n, p.requires_grad) for n, p in model.named_parameters()])

x = torch.randn(4, 3)
model(x).sum().backward()
print('weight.grad:', model.weight.grad)      # None because it is frozen
print('bias.grad  :', model.bias.grad)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('trainable parameters:', trainable)
