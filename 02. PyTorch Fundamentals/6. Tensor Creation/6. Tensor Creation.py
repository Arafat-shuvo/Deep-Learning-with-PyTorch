"""
06. Tensor Creation

Concept:
    There are many ways to create tensors: from data, with fixed values,
    with ranges, with random numbers, or by copying the shape of another tensor.
"""
# বাংলা ব্যাখ্যা:
#   Tensor বানানোর অনেক উপায়: ডেটা থেকে, নির্দিষ্ট মান দিয়ে, range দিয়ে, random সংখ্যা দিয়ে,
#   অথবা অন্য tensor-এর shape নকল করে।

import numpy as np
import torch

# ---------- From data ----------
# বাংলা: Python list থেকে tensor
print('From list      :', torch.tensor([1, 2, 3]))
print('Nested list    :\n', torch.tensor([[1, 2], [3, 4]]))        # list-এর ভেতর list = 2-D tensor
print('With dtype     :', torch.tensor([1, 2, 3], dtype=torch.float32))   # dtype নিজে ঠিক করা

# ---------- From NumPy (shares memory!) ----------
# বাংলা: from_numpy নতুন কপি বানায় না, NumPy array-এর সাথে একই মেমরি শেয়ার করে;
#        তাই arr বদলালে t-ও বদলায়
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)
arr[0] = 100.0
print('\nfrom_numpy shares memory:', t)          # first element is 100.
t_copy = torch.tensor(arr)                         # torch.tensor makes a copy
                                                   # torch.tensor আলাদা কপি বানায়, মেমরি শেয়ার হয় না

# ---------- Fixed values ----------
print('\nzeros :\n', torch.zeros(2, 3))             # সব 0
print('ones  :\n', torch.ones(2, 3))               # সব 1
print('full  :\n', torch.full((2, 3), 7.0))        # সব 7.0 (যেকোনো নির্দিষ্ট মান)
print('eye   :\n', torch.eye(3))                   # identity matrix

# ---------- Ranges ----------
print('\narange(0, 10, 2):', torch.arange(0, 10, 2))      # 0 থেকে <10, ২ করে লাফে: [0,2,4,6,8]
print('linspace(0, 1, 5):', torch.linspace(0, 1, 5))       # 0 ও 1-এর মধ্যে সমান দূরত্বে ৫টা মান

# ---------- Random ----------
torch.manual_seed(42)                              # reproducible results
                                                   # seed ঠিক করলে প্রতিবার একই random সংখ্যা আসে
print('\nrand (uniform 0-1):\n', torch.rand(2, 3))      # 0 থেকে 1 এর মধ্যে সমবন্টিত
print('randn (normal)    :\n', torch.randn(2, 3))      # normal distribution (গড় 0, std 1)
print('randint 0..9      :\n', torch.randint(0, 10, (2, 3)))   # 0 থেকে 9 পর্যন্ত random পূর্ণসংখ্যা
print('randperm(5)       :', torch.randperm(5))          # 0-4 এর এলোমেলো সাজানো (shuffle)

# ---------- Like another tensor ----------
# বাংলা: অন্য tensor-এর মতো একই shape ও dtype-এর নতুন tensor
base = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print('\nzeros_like:\n', torch.zeros_like(base))
print('ones_like :\n', torch.ones_like(base))
print('rand_like :\n', torch.rand_like(base))

# ---------- Empty (uninitialized values, do not read them before writing) ----------
# বাংলা: empty শুধু জায়গা নেয়, ভেতরে আবর্জনা (garbage) মান থাকতে পারে; লেখার আগে পড়া যাবে না
print('\nempty shape:', torch.empty(2, 2).shape)
