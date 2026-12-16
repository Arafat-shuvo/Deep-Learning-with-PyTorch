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
# বাংলা ব্যাখ্যা:
#   Shape বলে প্রতিটা dimension-এ কয়টা element আছে। Deep learning-এ বেশিরভাগ bug আসে shape মিলতে না পারার কারণে,
#   তাই সবসময় shape যাচাই করা উচিত।
#   সাধারণ shape: ট্যাবুলার (batch, features), সিকোয়েন্স (batch, seq_len, features),
#   ছবি (batch, channels, height, width) = (N, C, H, W)

import torch

images = torch.randn(32, 3, 224, 224)   # a batch of 32 RGB images
                                         # ৩২টা RGB ছবির batch (৩ channel, ২২৪×২২৪ পিক্সেল), মানগুলো random

print('shape            :', images.shape)
print('batch size       :', images.shape[0])     # প্রথম dimension = batch size = 32
print('channels         :', images.size(1))      # size(1) মানে দ্বিতীয় dimension = 3
print('number of dims   :', images.dim(), '(same as ndim =', images.ndim, ')')   # dim() আর ndim একই
print('total elements   :', images.numel())      # সব dimension গুণ করলে মোট element
print('last dimension   :', images.shape[-1])    # শেষ dimension (width) = 224

# ---------- Shapes in a linear layer ----------
# বাংলা: (8,10) @ (10,4) → (8,4); ভেতরের দুটো 10 মিলতে হবে, বাকি দুটো ফলাফলের shape
x = torch.randn(8, 10)       # 8 samples, 10 features
W = torch.randn(10, 4)       # weights: 10 inputs -> 4 outputs
out = x @ W
print('\n(8, 10) @ (10, 4) ->', tuple(out.shape))

# ---------- Shape mismatch error ----------
# বাংলা: (2,3) @ (2,3) গুণ করা যায় না, তাই RuntimeError আসবে এবং আমরা তা ধরে বার্তা দেখাচ্ছি
try:
    torch.randn(2, 3) @ torch.randn(2, 3)
except RuntimeError as e:
    print('\nShape error:', e)

# ---------- Sequence data ----------
seq = torch.randn(16, 50, 128)   # 16 sentences, 50 tokens, 128-dim embeddings
                                  # ১৬টা বাক্য, প্রতিটায় ৫০টা token, প্রতি token-এর ১২৮ মাত্রিক vector
batch, seq_len, features = seq.shape    # shape-কে তিনটা variable-এ ভাঙা (unpacking)
print('\nbatch =', batch, '| seq_len =', seq_len, '| features =', features)

# ---------- Checking shapes with assert ----------
# বাংলা: assert দিয়ে shape যাচাই করলে ভুল হলে সাথে সাথে error দেবে, বার্তাসহ
assert images.shape == (32, 3, 224, 224), 'Unexpected image batch shape'
print('Shape check passed.')
