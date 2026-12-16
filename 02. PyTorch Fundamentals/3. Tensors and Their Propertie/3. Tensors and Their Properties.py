"""
03. Tensors and Their Properties

Concept:
    A tensor is an n-dimensional array that can live on CPU or GPU and supports
    automatic differentiation.
    Important properties: shape, dtype, device, ndim, numel, requires_grad.
"""
# বাংলা ব্যাখ্যা:
#   Tensor হলো n-মাত্রিক array, যা CPU বা GPU-তে থাকতে পারে এবং স্বয়ংক্রিয় differentiation (autograd) সাপোর্ট করে।
#   গুরুত্বপূর্ণ বৈশিষ্ট্য: shape (আকৃতি), dtype (ডেটার ধরন), device (কোথায় আছে), ndim (মাত্রা),
#   numel (মোট element), requires_grad (gradient হিসাব হবে কিনা)।

import torch

# ২x৩ আকারের একটা tensor (float মান, তাই dtype হবে float32)
t = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

print('Tensor:\n', t)
print('shape             :', t.shape)        # torch.Size([2, 3])
                                              # আকৃতি: ২ row, ৩ column
print('size()            :', t.size())       # shape-এর মতোই, আরেকটা পদ্ধতি
print('ndim              :', t.ndim)         # number of dimensions
                                              # মাত্রা সংখ্যা = ২
print('number of elements:', t.numel())       # 6
                                              # মোট element সংখ্যা
print('dtype             :', t.dtype)         # torch.float32
                                              # ডেটার ধরন (32-bit float)
print('device            :', t.device)        # cpu
                                              # tensor কোথায় আছে (cpu বা cuda)
print('requires_grad     :', t.requires_grad)  # ডিফল্টে False
print('bytes per element :', t.element_size()) # প্রতি element-এ কত বাইট (float32 = 4)
print('is floating point :', t.is_floating_point())   # দশমিক ধরনের কিনা

# ---------- Data types ----------
# বাংলা: পূর্ণসংখ্যার list দিলে PyTorch ডিফল্টে int64 বানায়, দশমিক দিলে float32
a = torch.tensor([1, 2, 3])
print('\nInteger list gives:', a.dtype)      # torch.int64
b = a.to(torch.float32)                      # same as a.float()
                                             # .to() দিয়ে dtype বদলানো যায়
c = torch.tensor([1, 2, 3], dtype=torch.float64)   # তৈরির সময়ই dtype ঠিক করে দেওয়া
print('Converted:', b.dtype, '| explicit:', c.dtype)

# ---------- Getting Python values out of a tensor ----------
# বাংলা: tensor থেকে সাধারণ Python / NumPy মান বের করা
s = torch.tensor(42.5)
print('item():', s.item())                    # works only for 1-element tensors
                                              # শুধু এক element-এর tensor থেকে সাধারণ Python সংখ্যা
print('tolist():', t.tolist())                # Python list-এ রূপান্তর
print('numpy():\n', t.numpy())                  # CPU tensors only
                                              # NumPy array-এ রূপান্তর (শুধু CPU tensor-এ চলে)

# ---------- requires_grad ----------
# বাংলা: requires_grad=True দিলে PyTorch এই tensor-এর উপর সব অপারেশন মনে রাখে (gradient হিসাবের জন্য)
w = torch.tensor([1.0, 2.0], requires_grad=True)
print('\nw.requires_grad:', w.requires_grad, '| w.grad_fn:', w.grad_fn)  # None for a leaf
                                                                          # সরাসরি তৈরি করা tensor (leaf)-এর grad_fn থাকে না (None)
print('(w * 2).grad_fn:', (w * 2).grad_fn)       # অপারেশনের ফলাফলে grad_fn থাকে (কোন অপারেশনে তৈরি তা মনে রাখে)
