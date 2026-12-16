"""
10. Tensor Operations

Concept:
    Element-wise math, reductions (sum, mean, max ...), comparisons and joining tensors.
"""
# বাংলা ব্যাখ্যা:
#   Element-wise গাণিতিক অপারেশন, reduction (sum, mean, max ইত্যাদি), তুলনা এবং tensor জোড়া লাগানো।

import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

# ---------- Element-wise arithmetic ----------
print('a + b :', a + b)                # [5, 7, 9]
print('a - b :', a - b)                # [-3, -3, -3]
print('a * b :', a * b)               # element-wise, NOT matrix multiplication
                                       # একই অবস্থানের গুণ, matrix গুণ নয়
print('a / b :', a / b)
print('a ** 2:', a ** 2)               # প্রতিটার বর্গ
print('a + 10:', a + 10)               # scalar সবার সাথে যোগ (broadcasting)

# ---------- In-place operations (end with _) ----------
# বাংলা: _ দিয়ে শেষ হওয়া ফাংশন নতুন tensor বানায় না, সেই tensor-কেই বদলায়
c = a.clone()                           # আগে কপি করা হলো, যাতে a নষ্ট না হয়
c.add_(5)                               # c-এর ভেতরেই 5 যোগ হলো
print('\nin-place add_ :', c)

# ---------- Math functions ----------
x = torch.tensor([1.0, 4.0, 9.0])
print('\nsqrt :', torch.sqrt(x))                                 # বর্গমূল
print('exp  :', torch.exp(torch.tensor([0.0, 1.0])))             # e^x
print('log  :', torch.log(x))                                    # প্রাকৃতিক লগ
print('abs  :', torch.abs(torch.tensor([-1.0, 2.0])))            # পরম মান
print('clamp:', torch.clamp(torch.tensor([-5.0, 0.5, 5.0]), min=0.0, max=1.0))   # মানকে [0, 1]-এর মধ্যে আটকে দেয়

# ---------- Reductions ----------
# বাংলা: reduction মানে অনেক মান থেকে কম সংখ্যক মান বের করা; dim দিয়ে দিক ঠিক করা যায়
m = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
print('\nsum all      :', m.sum())                     # সবার যোগফল = 21
print('sum dim=0    :', m.sum(dim=0))                 # per column
                                                       # প্রতি column-এর যোগ
print('sum dim=1    :', m.sum(dim=1))                 # per row
                                                       # প্রতি row-এর যোগ
print('mean         :', m.mean())                     # গড়
print('std          :', m.std())                      # standard deviation
print('max          :', m.max(), '| argmax:', m.argmax())      # সর্বোচ্চ মান ও তার index (flatten করে)
print('min dim=1    :', m.min(dim=1).values)           # প্রতি row-এর সর্বনিম্ন মান
print('keepdim shape:', m.sum(dim=1, keepdim=True).shape)   # (2, 1)
                                                              # keepdim=True দিলে dimension হারায় না
print('cumsum       :', torch.cumsum(a, dim=0))       # ক্রমবর্ধমান যোগ: [1, 3, 6]
print('prod         :', torch.prod(a))                # সবার গুণফল = 6

# ---------- Comparison ----------
print('\na > 1.5     :', a > 1.5)                         # True/False tensor
print('equal      :', torch.equal(a, a.clone()))      # হুবহু সমান কিনা
print('allclose   :', torch.allclose(a, a + 1e-9))    # প্রায় সমান (সামান্য ভুল গ্রহণযোগ্য) কিনা

# ---------- Sorting ----------
s = torch.tensor([3.0, 1.0, 2.0])
values, indices = torch.sort(s, descending=True)      # বড় থেকে ছোট সাজানো
print('\nsorted:', values, '| indices:', indices)
print('topk 2:', torch.topk(s, 2))                    # সবচেয়ে বড় ২টা মান ও তাদের index

# ---------- Joining tensors ----------
print('\ncat   dim=0:', torch.cat([a, b], dim=0).shape)         # (6,)
                                                                 # cat: ইতিমধ্যে থাকা dimension বরাবর জোড়া লাগায়
print('stack dim=0:', torch.stack([a, b], dim=0).shape)         # (2, 3) new dimension
                                                                 # stack: নতুন dimension তৈরি করে জোড়া লাগায়
