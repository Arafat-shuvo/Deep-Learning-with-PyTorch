"""
12. Broadcasting

Concept:
    Broadcasting lets PyTorch do element-wise operations on tensors of different
    shapes without copying data.

Rules (compare shapes from the last dimension backwards):
    1. Dimensions are compatible if they are equal, or one of them is 1.
    2. Missing dimensions on the left are treated as 1.
    3. The result takes the larger size in each dimension.
"""
# বাংলা ব্যাখ্যা:
#   Broadcasting মানে ভিন্ন shape-এর tensor-এর মধ্যে ডেটা কপি না করে element-wise অপারেশন করা।
#   নিয়ম (শেষ dimension থেকে বামে মিলিয়ে দেখা হয়):
#     ১. সমান অথবা একটা 1 হলে তারা সামঞ্জস্যপূর্ণ।
#     ২. বামে কম dimension থাকলে সেখানে 1 ধরা হয়।
#     ৩. ফলাফলে প্রতি dimension-এ বড় size টা থাকে।

import torch

# ---------- Scalar ----------
a = torch.tensor([1.0, 2.0, 3.0])
print('vector + scalar:', a + 10)      # 10 সব element-এর সাথে যোগ হয়

# ---------- (2, 3) + (3,) ----------
m = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
row = torch.tensor([10.0, 20.0, 30.0])
print('\n(2,3) + (3,):\n', m + row)                 # row is added to every row
                                                     # row প্রতিটা সারিতে যোগ হয়

# ---------- (2, 3) + (2, 1) ----------
col = torch.tensor([[100.0], [200.0]])
print('\n(2,3) + (2,1):\n', m + col)                 # column is added to every column
                                                     # 100 প্রথম row-এ, 200 দ্বিতীয় row-এ যোগ হয়

# ---------- (3, 1) + (1, 4) -> (3, 4) ----------
x = torch.tensor([[1], [2], [3]])
y = torch.tensor([[10, 20, 30, 40]])
print('\n(3,1) + (1,4):\n', x + y)       # দুই দিকে প্রসারিত হয়ে (3, 4)

# ---------- Same thing with explicit expand ----------
# বাংলা: expand() দিয়ে হাতে shape বড় করলেও একই ফল (ডেটা কপি হয় না)
print('\nexpand gives the same:', torch.equal(x + y, x.expand(3, 4) + y.expand(3, 4)))

# ---------- Incompatible shapes ----------
# বাংলা: (2,3) ও (2,) মেলে না (শেষ dimension 3 আর 2, কোনটাই 1 নয়)
try:
    torch.ones(2, 3) + torch.ones(2)
except RuntimeError as e:
    print('\nCannot broadcast (2,3) with (2,):', e)

# ---------- Practical use: normalize each column ----------
# বাংলা: প্রতি column-এর গড় বিয়োগ করে std দিয়ে ভাগ (standardization)
data = torch.tensor([[1.0, 200.0],
                     [2.0, 400.0],
                     [3.0, 600.0]])
mean = data.mean(dim=0)                              # shape (2,)
                                                      # প্রতি column-এর গড়
std = data.std(dim=0)                                # shape (2,)
                                                      # প্রতি column-এর standard deviation
normalized = (data - mean) / std                     # broadcasting (3,2) with (2,)
print('\nnormalized:\n', normalized)
print('column means ~ 0:', normalized.mean(dim=0))   # প্রতি column-এর গড় প্রায় 0 হওয়া উচিত

# ---------- Watch out: accidental broadcasting ----------
# বাংলা: সাবধান! (5,1) থেকে (5,) বিয়োগ করলে (5,5) আসে, যা loss হিসাবে ভুল ফল দেয়
pred = torch.randn(5, 1)
target = torch.randn(5)
print('\n(5,1) - (5,) gives', (pred - target).shape, ' <- (5,5), probably a bug!')
