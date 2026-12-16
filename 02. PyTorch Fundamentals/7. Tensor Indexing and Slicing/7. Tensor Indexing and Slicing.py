"""
07. Tensor Indexing and Slicing

Concept:
    Tensors are indexed like NumPy arrays: tensor[row, column].
    Slicing uses start:stop:step. Slices are views, so they share memory.
"""
# বাংলা ব্যাখ্যা:
#   Tensor-এর indexing NumPy-এর মতোই: tensor[row, column]।
#   Slicing-এর সিনট্যাক্স start:stop:step। Slice হলো view, তাই মেমরি শেয়ার করে
#   (slice বদলালে মূল tensor বদলায়)।

import torch

x = torch.arange(1, 13).reshape(3, 4)       # 1–12 কে 3 row × 4 column-এ সাজানো
print('x =\n', x)

# ---------- Basic indexing ----------
print('\nx[0]      :', x[0])          # first row
                                    # প্রথম row পুরোটা
print('x[1, 2]   :', x[1, 2])       # single element
                                    # দ্বিতীয় row, তৃতীয় columnের একটা মান
print('x[-1]     :', x[-1])         # last row
                                    # শেষ row (নেগেটিভ index শেষ থেকে গোনে)
print('x[-1, -1] :', x[-1, -1])     # last element
                                    # সবশেষ element

# ---------- Slicing ----------
print('\nx[:, 0]   :', x[:, 0])      # first column
                                      # সব row, শুধু প্রথম column
print('x[1:, :2] :\n', x[1:, :2])   # rows 1.., columns 0-1
                                      # row 1 থেকে শেষ, column 0 ও 1
print('x[::2]    :\n', x[::2])      # every second row
                                      # একটা পরপর row
print('x[..., -1]:', x[..., -1])    # ellipsis: last column
                                      # ... (ellipsis) মানে বাকি সব dimension; এখানে শেষ column

# ---------- Slices are views ----------
# বাংলা: slice একই মেমরি শেয়ার করে, তাই view বদলালে x-ও বদলাবে
view = x[0, :2]
view[0] = 99
print('\nAfter changing the slice, x[0, 0] =', x[0, 0].item())     # 99 হয়ে গেছে

# ---------- Boolean mask ----------
# বাংলা: শর্ত দিয়ে element বাছাই ও মান বসানো
y = torch.tensor([5, -2, 7, -9, 0])
mask = y > 0
print('\nmask      :', mask)
print('y[mask]   :', y[mask])         # only positive values
                                      # শুধু ধনাত্বক মান
y[y < 0] = 0                        # assign using a mask
                                      # mask দিয়ে বাছা জায়গায় 0 বসানো (ঋণাত্বকগুলো 0 হলো)
print('negatives replaced:', y)

# ---------- Fancy (list) indexing ----------
# বাংলা: list দিয়ে একসাথে অনেক index-এর element তোলা
z = torch.tensor([10, 20, 30, 40, 50])
print('\nz[[0, 2, 4]]:', z[[0, 2, 4]])     # index 0, 2, 4 → [10, 30, 50]
print('index_select :', torch.index_select(z, 0, torch.tensor([1, 3])))   # dim 0-এ index 1 ও 3 বাছা

# ---------- where ----------
# বাংলা: শর্ত সত্য হলে z-এর মান, নইলে 0
print('\ntorch.where:', torch.where(z > 25, z, torch.zeros_like(z)))

# ---------- Index of max, then use it ----------
scores = torch.tensor([0.1, 0.7, 0.2])
print('\nargmax:', scores.argmax().item())     # সর্বোচ্চ মানের index = 1 (classification-এ প্রিডিক্টেড ক্লাস বের করতে লাগে)
