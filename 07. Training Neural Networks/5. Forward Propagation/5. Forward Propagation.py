"""
05. Forward Propagation

Concept:
    Forward propagation pushes the input through every layer to get predictions.
        h1 = relu(x W1^T + b1)
        h2 = relu(h1 W2^T + b2)
        logits = h2 W3^T + b3
    The logits become probabilities with softmax, and the predicted class is the argmax.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(2, 16), nn.ReLU(),
    nn.Linear(16, 8), nn.ReLU(),
    nn.Linear(8, 2),
)
x = torch.randn(5, 2)                                       # a batch of 5 samples

# ---------- 1. Call the model ----------
logits = model(x)
print('input shape :', tuple(x.shape))
print('logits shape:', tuple(logits.shape))
print('logits:\n', logits.detach())

# ---------- 2. Do the same by hand ----------
W1, b1 = model[0].weight, model[0].bias
W2, b2 = model[2].weight, model[2].bias
W3, b3 = model[4].weight, model[4].bias

h1 = torch.relu(x @ W1.T + b1)
h2 = torch.relu(h1 @ W2.T + b2)
manual = h2 @ W3.T + b3
print('\nmanual forward equals model(x):', torch.allclose(logits, manual, atol=1e-6))

# ---------- 3. Look at the shape after every layer ----------
print('\nshape after each layer:')
h = x
for layer in model:
    h = layer(h)
    print('  {:<28} -> {}'.format(str(layer), tuple(h.shape)))

# ---------- 4. Capture intermediate activations with hooks ----------
activations = {}


def save_output(name):
    def hook(module, inputs, output):
        activations[name] = output.detach()
    return hook


handles = [model[1].register_forward_hook(save_output('relu1')),
           model[3].register_forward_hook(save_output('relu2'))]
model(x)
for h_ in handles:
    h_.remove()
for name, act in activations.items():
    print('\n{}: shape {} | share of zeros {:.2f}'.format(name, tuple(act.shape), (act == 0).float().mean().item()))

# ---------- 5. From logits to a prediction ----------
probs = F.softmax(logits, dim=1)
preds = probs.argmax(dim=1)
print('\nprobabilities:\n', probs.detach())
print('row sums     :', probs.sum(dim=1).detach())
print('predicted classes:', preds.tolist())

# ---------- 6. Inference without building a graph ----------
model.eval()
with torch.no_grad():
    out = model(x)
print('\ninside no_grad: requires_grad =', out.requires_grad)
print('batch size does not matter, single sample shape:', tuple(model(x[:1]).shape))
