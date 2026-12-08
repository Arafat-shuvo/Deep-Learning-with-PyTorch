"""
05. Tensor Dimensions and Shapes

Concept:
    The shape tells how many elements exist along each dimension.
    Most deep learning bugs are shape bugs, so always check shapes.

Common shapes:
    Tabular batch : (batch, features)
    Sequence batch: (batch, seq_len, features)
    Image batch   : (batch, channels, height, width)   -> (N, C, H, W)
"""
import torch

images = torch.randn(32, 3, 224, 224)   # a batch of 32 RGB images

print('shape            :', images.shape)
print('batch size       :', images.shape[0])
print('channels         :', images.size(1))
print('number of dims   :', images.dim(), '(same as ndim =', images.ndim, ')')
print('total elements   :', images.numel())
print('last dimension   :', images.shape[-1])

# ---------- Shapes in a linear layer ----------
x = torch.randn(8, 10)       # 8 samples, 10 features
W = torch.randn(10, 4)       # weights: 10 inputs -> 4 outputs
out = x @ W
print('\n(8, 10) @ (10, 4) ->', tuple(out.shape))

# ---------- Shape mismatch error ----------
try:
    torch.randn(2, 3) @ torch.randn(2, 3)
except RuntimeError as e:
    print('\nShape error:', e)

# ---------- Sequence data ----------
seq = torch.randn(16, 50, 128)   # 16 sentences, 50 tokens, 128-dim embeddings
batch, seq_len, features = seq.shape
print('\nbatch =', batch, '| seq_len =', seq_len, '| features =', features)

# ---------- Checking shapes with assert ----------
assert images.shape == (32, 3, 224, 224), 'Unexpected image batch shape'
print('Shape check passed.')
