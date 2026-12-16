"""
Broadcasting (NumPy)

Concept:
    Broadcasting lets NumPy combine arrays of different shapes without copying data.

Rules (compare shapes from the last dimension backwards):
    1. Two dimensions are compatible if they are equal or one of them is 1.
    2. Missing dimensions on the left count as 1.
    3. The result has the larger size in each dimension.
"""
# বাংলা ব্যাখ্যা:
#   Broadcasting মানে ভিন্ন shape-এর অ্যারেকে ডাটা কপি না করেই একসাথে অপারেশনে ব্যবহার করা।
#   নিয়ম (shape ডান দিক থেকে বামে মিলিয়ে দেখা হয়):
#     ১. দুটো dimension সমান হলে অথবা একটা 1 হলে তারা সামঞ্জস্যপূর্ণ।
#     ২. বাম দিকে dimension কম থাকলে সেখানে 1 ধরে নেওয়া হয়।
#     ৩. ফলাফলে প্রতিটা dimension-এ বড় সাইজটা থাকে।

import numpy as np

# ---------- Scalar ----------
# বাংলা: একটা সংখ্যা (scalar) পুরো অ্যারের প্রতিটা element-এর সাথে যোগ হয়
a = np.array([1, 2, 3])
print('array + scalar:', a + 10)                       # [11, 12, 13]

# ---------- (2, 3) + (3,) ----------
# বাংলা: (3,) shape-কে (1, 3) ধরা হয়, তারপর প্রতিটা row-তে যোগ হয়
m = np.array([[1, 2, 3],
              [4, 5, 6]])
row = np.array([10, 20, 30])
print('\n(2,3) + (3,):\n', m + row)                       # row added to every row
                                                         # row প্রতিটা সারিতে যোগ হয়েছে

# ---------- (2, 3) + (2, 1) ----------
# বাংলা: (2, 1) এর column টা তিনটা column জুড়েই ছড়িয়ে যোগ হয়
col = np.array([[100], [200]])
print('\n(2,3) + (2,1):\n', m + col)                      # column added to every column
                                                         # প্রথম row-তে 100, দ্বিতীয় row-তে 200 যোগ হয়েছে

# ---------- (3, 1) + (1, 4) -> (3, 4) ----------
# বাংলা: দুই দিকেই প্রসারিত হয়ে (3, 4) shape-এর ফলাফল তৈরি হয়
x = np.array([[1], [2], [3]])
y = np.array([[10, 20, 30, 40]])
print('\n(3,1) + (1,4):\n', x + y)

# ---------- np.newaxis to line up dimensions ----------
# বাংলা: np.newaxis দিয়ে জোর করে নতুন dimension (size 1) যোগ করে shape মেলানো যায়
v = np.array([1, 2, 3])
w = np.array([10, 20])
print('\nouter sum with newaxis:\n', v[:, np.newaxis] + w[np.newaxis, :])   # (3,1) + (1,2)
                                                         # ফলাফল (3, 2): প্রতিটা v-এর সাথে প্রতিটা w যোগ (outer sum)

# ---------- Seeing the broadcast shapes ----------
# বাংলা: broadcast করলে ফলাফলের shape কী হবে তা আগে থেকেই দেখে নেওয়া যায়
print('\nbroadcast shape:', np.broadcast(x, y).shape)
bx, by = np.broadcast_arrays(x, y)                       # দুটোকেই পূর্ণ আকারে (view হিসেবে) প্রসারিত করে
print('broadcast_arrays shapes:', bx.shape, by.shape)
print('broadcast_to (no copy):\n', np.broadcast_to(np.array([1, 2, 3]), (2, 3)))   # নির্দিষ্ট shape-এ প্রসারিত, ডাটা কপি হয় না

# ---------- Incompatible shapes ----------
# বাংলা: (2, 3) আর (2,) মেলে না, কারণ শেষ dimension 3 আর 2 সমান নয় এবং কোনোটাই 1 নয়
try:
    np.ones((2, 3)) + np.ones(2)
except ValueError as err:
    print('\nCannot broadcast (2,3) with (2,):', err)     # ValueError ধরে error বার্তা দেখাচ্ছি

# ---------- Practical use 1: normalize each column ----------
# বাংলা: প্রতিটা column থেকে তার গড় বিয়োগ করে standard deviation দিয়ে ভাগ (standardization)।
#        এটা ML-এ feature-কে একই স্কেলে আনতে খুব ব্যবহৃত হয়
data = np.array([[1.0, 200.0],
                 [2.0, 400.0],
                 [3.0, 600.0]])
normalized = (data - data.mean(axis=0)) / data.std(axis=0)   # (3,2) with (2,)
                                                              # mean ও std-এর shape (2,), যা broadcasting-এ প্রতিটা row-তে প্রয়োগ হয়
print('\nnormalized columns:\n', np.round(normalized, 3))
print('column means:', np.round(normalized.mean(axis=0), 6))   # normalize-এর পর প্রতিটা column-এর গড় ≈ 0 হওয়া উচিত

# ---------- Practical use 2: image channel normalization ----------
# বাংলা: ছবির প্রতিটা রঙের channel (R, G, B) আলাদাভাবে normalize করা, deep learning-এ খুব সাধারণ
rng = np.random.default_rng(0)
img = rng.integers(0, 256, size=(4, 4, 3)).astype(float)      # H, W, C
                                                              # ৪x৪ পিক্সেলের ছবি, ৩ channel, মান 0 থেকে 255
ch_mean = img.mean(axis=(0, 1))                               # shape (3,)
                                                              # উচ্চতা ও প্রস্থ বরাবর গড়, ফলে প্রতি channel-এ একটা গড়
ch_std = img.std(axis=(0, 1))
img_norm = (img - ch_mean) / ch_std                           # (4,4,3) with (3,)
print('\nchannel means after normalization:', np.round(img_norm.mean(axis=(0, 1)), 6))   # ≈ 0 হওয়া উচিত

# ---------- Practical use 3: pairwise distances without loops ----------
# বাংলা: loop ছাড়াই P-এর প্রতিটা বিন্দু থেকে Q-এর প্রতিটা বিন্দুর দূরত্ব বের করা
P = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 3.0]])   # (4, 2)
Q = np.array([[0.0, 1.0], [2.0, 2.0], [4.0, 0.0]])               # (3, 2)
diff = P[:, np.newaxis, :] - Q[np.newaxis, :, :]                 # (4, 1, 2) - (1, 3, 2) -> (4, 3, 2)
                                                                 # broadcasting-এ সব জোড়ার পার্থক্য একবারে পাওয়া যায়
dist = np.sqrt((diff ** 2).sum(axis=-1))                         # (4, 3)
                                                                 # শেষ axis বরাবর বর্গের যোগ, তারপর বর্গমূল = Euclidean দূরত্ব
print('\ndistance matrix shape:', dist.shape)
print(np.round(dist, 3))
print('check one pair:', np.linalg.norm(P[1] - Q[2]).round(3), '==', dist[1, 2].round(3))   # একটা জোড়া হাতে যাচাই

# ---------- Accidental broadcasting bug ----------
# বাংলা: সাবধান! (5,1) থেকে (5,) বিয়োগ করলে ৫টার বদলে ২৫টা মান পাওয়া যায়।
#        loss হিসাবের সময় এই ভুল প্রায়ই হয়, তাই shape সবসময় মিলিয়ে নেওয়া উচিত
pred = np.zeros((5, 1))
target = np.zeros(5)
print('\n(5,1) - (5,) gives shape', (pred - target).shape, '<- (5,5), probably a bug')
