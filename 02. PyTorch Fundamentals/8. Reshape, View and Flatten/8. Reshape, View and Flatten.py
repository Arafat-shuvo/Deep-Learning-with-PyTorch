"""
08. Reshape, View and Flatten

Concept:
    reshape() and view() change the shape without changing the data.
    view() needs a contiguous tensor and always shares memory.
    reshape() works on any tensor (copies only if it must).
    flatten() collapses dimensions into one.
"""
# বাংলা ব্যাখ্যা:
#   reshape() ও view() ডেটা অক্ষত রেখে শুধু shape বদলায়।
#   view() শুধু contiguous (মেমরিতে পরপর সাজানো) tensor-এ চলে ও সবসময় মেমরি শেয়ার করে।
#   reshape() যেকোনো tensor-এ চলে (দরকার হলে তবেই কপি করে)।
#   flatten() অনেক dimension এক করে ফেলে।

import torch

x = torch.arange(12)       # 0 থেকে 11, shape (12,)
print('x         :', x, x.shape)

# ---------- reshape and view ----------
r = x.reshape(3, 4)        # 3 row × 4 column
v = x.view(3, 4)           # একই কাজ, কিন্তু সবসময় মেমরি শেয়ার করে
print('reshape(3, 4):\n', r)
print('reshape(-1, 6):', x.reshape(-1, 6).shape)   # -1 means infer this dimension
                                                    # -1 মানে PyTorch নিজে হিসাব করবে (এখানে 2) → (2, 6)

# view shares memory with the original
# বাংলা: view বদলালে মূল x-ও বদলাবে
v[0, 0] = 100
print('\nAfter v[0, 0] = 100, x[0] =', x[0].item())

# ---------- contiguity ----------
# বাংলা: transpose করলে মেমরির ক্রম বদলায় না, শুধু দেখার ভঙ্গি বদলায়; তাই তা contiguous থাকে না
t = r.t()                                           # transpose is not contiguous
print('\ntransposed is contiguous:', t.is_contiguous())    # False
try:
    t.view(12)                                      # non-contiguous-এ view() কাজ করে না
except RuntimeError as e:
    print('view() failed on non-contiguous tensor.')
print('reshape works      :', t.reshape(12).shape)   # reshape নিজে কপি করে সমস্যা সমাধান করে
print('contiguous().view():', t.contiguous().view(12).shape)   # আগে contiguous() করে তারপর view

# ---------- flatten ----------
img = torch.randn(2, 3, 4, 4)                       # (N, C, H, W)
                                                    # ২টা ছবি, 3 channel, 4×4
print('\nflatten all        :', img.flatten().shape)               # (96,)
                                                                 # সব এক সারিতে
print('flatten(start_dim=1):', img.flatten(start_dim=1).shape)   # (2, 48) keeps the batch
                                                                   # batch dimension ঠিক রেখে বাকিগুলো flatten (CNN → Linear layer-এ যেতে লাগে)
print('nn.Flatten         :', torch.nn.Flatten()(img).shape)      # same, as a layer
                                                                    # model-এ layer হিসেবে ব্যবহারের জন্য

# ---------- permute (reorder dimensions) ----------
# বাংলা: permute dimension-গুলোর ক্রম বদলায় (যেমন PyTorch-এর NCHW থেকে NHWC)
nhwc = img.permute(0, 2, 3, 1)                      # (N, C, H, W) -> (N, H, W, C)
print('\npermute:', img.shape, '->', nhwc.shape)
