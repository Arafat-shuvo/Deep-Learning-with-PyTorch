"""
Array Operations (NumPy)

Concept:
    NumPy applies operations to whole arrays at once (vectorization), which is much
    faster than Python loops. PyTorch tensors follow almost the same rules.
"""
# বাংলা ব্যাখ্যা:
#   NumPy-তে একটা অ্যারের সব element-এর উপর একসাথে অপারেশন চালানো যায় (একে vectorization বলে)।
#   Python-এর for loop এর চেয়ে এটা অনেক দ্রুত, কারণ ভেতরে C দিয়ে লেখা অপ্টিমাইজড কোড চলে।
#   PyTorch tensor-এর নিয়মকানুনও প্রায় একই, তাই এই ফাইলটা PyTorch শেখার ভিত্তি।

# NumPy লাইব্রেরি ইমপোর্ট করছি, সংক্ষেপে np নামে ব্যবহার করব
import numpy as np

# দুটো সাধারণ 1-D অ্যারে (vector) বানাচ্ছি, পরের অপারেশনগুলোতে এগুলো ব্যবহার হবে
a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

# ---------- Element-wise arithmetic ----------
# বাংলা: Element-wise মানে একই index-এর element-এর সাথে element-এর অপারেশন
print('a + b :', a + b)                     # [11, 22, 33, 44]
print('a * b :', a * b)                      # element-wise, not matrix multiplication
                                             # (এটা matrix গুণ নয়, প্রতিটা জোড়ার গুণ: [10, 40, 90, 160])
print('b / a :', b / a)                     # ভাগও element-wise: [10, 10, 10, 10]
print('a ** 2:', a ** 2)                    # প্রতিটা element-এর বর্গ: [1, 4, 9, 16]
print('a + 5 :', a + 5)                     # scalar সবার সাথে যোগ হয় (এটাই broadcasting)

# ---------- Universal functions ----------
# বাংলা: Universal function (ufunc) প্রতিটা element-এর উপর আলাদাভাবে কাজ করে
x = np.array([1.0, 4.0, 9.0])
print('\nsqrt:', np.sqrt(x))                # বর্গমূল: [1, 2, 3]
print('exp :', np.exp(np.array([0.0, 1.0])))  # e^x: [1, 2.718...]
print('log :', np.log(x))                   # প্রাকৃতিক লগারিদম (ln)
print('abs :', np.abs(np.array([-1, 2, -3])))  # absolute value: [1, 2, 3]

# ---------- Aggregations ----------
# বাংলা: Aggregation মানে অনেক মানকে কমিয়ে একটা (বা কম সংখ্যক) মানে আনা, যেমন sum, mean
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print('\nsum all   :', m.sum())              # সব element-এর যোগফল = 21
print('sum axis=0:', m.sum(axis=0), '(per column)')   # axis=0 মানে উপর থেকে নিচে, প্রতিটা column-এর যোগ
print('sum axis=1:', m.sum(axis=1), '(per row)')      # axis=1 মানে বাম থেকে ডানে, প্রতিটা row-এর যোগ
print('mean      :', m.mean())              # গড়
print('std       :', round(m.std(), 4))     # standard deviation (বিস্তার মাপে), ৪ দশমিক পর্যন্ত
print('max / min :', m.max(), m.min())     # সর্বোচ্চ ও সর্বনিম্ন মান
print('argmax    :', m.argmax(), '| argmax axis=1:', m.argmax(axis=1))   # সর্বোচ্চ মানের index (flatten করে / প্রতিটা row-এ)
print('keepdims  :', m.sum(axis=1, keepdims=True).shape)   # keepdims=True দিলে dimension হারায় না: shape (2, 1) থাকে
print('cumsum    :', np.cumsum(a))         # cumulative sum (ক্রমবর্ধমান যোগ): [1, 3, 6, 10]

# ---------- Comparison and boolean masks ----------
# বাংলা: তুলনা করলে True/False-এর অ্যারে (mask) পাওয়া যায়, যা দিয়ে element ফিল্টার করা যায়
vals = np.array([5, -2, 7, -9, 0])
mask = vals > 0                             # কোনগুলো ০ এর চেয়ে বড় তার mask
print('\nmask      :', mask)
print('vals[mask]:', vals[mask])            # শুধু True জায়গার মানগুলো বের হবে: [5, 7]
print('count > 0 :', mask.sum())            # True = 1, তাই sum করলে কতগুলো True তা পাই
print('any / all :', (vals > 0).any(), (vals > -10).all())   # any = অন্তত একটা True? / all = সবগুলো True?
print('where     :', np.where(vals > 0, vals, 0))   # শর্ত সত্য হলে vals, নইলে 0 (negative গুলো 0 হয়ে যায়)
print('clip      :', np.clip(vals, -1, 5))  # মানগুলোকে [-1, 5] সীমার মধ্যে আটকে দেয়

# ---------- Sorting and unique ----------
r = np.array([3, 1, 2, 3, 1])
print('\nsort   :', np.sort(r))             # ছোট থেকে বড় সাজানো: [1, 1, 2, 3, 3]
print('argsort:', np.argsort(r))            # সাজানোর পর কোন element আগে ছিল কোন index-এ, সেই index-এর তালিকা
print('unique :', np.unique(r))             # ডুপ্লিকেট বাদ দিয়ে ইউনিক মান: [1, 2, 3]
values, counts = np.unique(r, return_counts=True)   # প্রতিটা ইউনিক মান কতবার এসেছে তাও নিচ্ছি
print('counts :', dict(zip(values.tolist(), counts.tolist())))   # {মান: সংখ্যা} dictionary আকারে

# ---------- Joining and splitting ----------
# বাংলা: অ্যারে জোড়া লাগানো ও ভাগ করা
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print('\nvstack:\n', np.vstack([A, B]))   # উপরে-নিচে জোড়া (vertical), shape (4, 2)
print('hstack:\n', np.hstack([A, B]))       # পাশাপাশি জোড়া (horizontal), shape (2, 4)
print('stack axis=0 shape:', np.stack([A, B], axis=0).shape)   # নতুন dimension তৈরি করে জোড়া: (2, 2, 2)
print('split:', np.split(np.arange(6), 3))  # ৬টা সংখ্যাকে ৩ ভাগে ভাগ: [0,1], [2,3], [4,5]

# ---------- Reshaping ----------
# বাংলা: ডাটা একই থাকে, শুধু আকৃতি (shape) বদলায়
z = np.arange(12)                           # 0 থেকে 11 পর্যন্ত
print('\nreshape (3, 4):\n', z.reshape(3, 4))      # 3 row, 4 column
print('reshape (-1, 6):', z.reshape(-1, 6).shape)   # -1 মানে NumPy নিজে হিসাব করে নেবে (এখানে 2), shape (2, 6)
print('flatten:', z.reshape(3, 4).flatten().shape)  # আবার 1-D করা: (12,)
print('transpose shape:', z.reshape(3, 4).T.shape)  # transpose এ row-column উল্টে যায়: (4, 3)

# ---------- Copy vs view ----------
# বাংলা: Slice করলে নতুন কপি হয় না, একই মেমরির একটা 'view' পাওয়া যায়
orig = np.array([1, 2, 3])
view = orig[:2]                             # প্রথম দুটো element-এর view
view[0] = 99                                # view বদলালে মূল অ্যারেও বদলে যাবে!
print('\nslice is a view, original changed:', orig)   # [99, 2, 3]
copy = orig.copy()                          # .copy() আলাদা স্বাধীন কপি বানায়
copy[0] = -1                                # কপি বদলালে মূল অ্যারে অপরিবর্তিত থাকে
print('copy does not change the original:', orig)

# ---------- Vectorized vs loop ----------
# বাংলা: loop ধীর, vectorized অপারেশন অনেক দ্রুত। এখানে loop মাত্র ১০০০টা, vectorized ১০ লাখটা
data = np.arange(1_000_000)
loop_total = 0
for v in data[:1000]:                       # Python loop: একটা একটা করে element
    loop_total += v * 2
print('\nloop over 1000 items:', loop_total, '| vectorized over 1,000,000:', (data * 2).sum())
