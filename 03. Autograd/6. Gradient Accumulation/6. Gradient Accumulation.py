"""
06. Gradient Accumulation

Concept:
    By default backward() ADDS new gradients to the existing .grad values.
    This is useful when the batch does not fit in memory: split it into
    micro-batches, call backward() on each, then do one optimizer step.
    Divide each micro-batch loss by the number of steps to get the same
    result as one large batch.
"""
# বাংলা ব্যাখ্যা:
#   backward() ডিফল্টে নতুন gradient-কে আগের .grad-এর সাথে যোগ করে (বদলায় না)।
#   এটা কাজে লাগে যখন পুরো batch একসাথে মেমরিতে আসে না: batch-কে ছোট ছোট micro-batch-এ ভাগ করে
#   প্রতিটিতে backward() চালানো হয়, তারপর একবার optimizer step।
#   প্রতি micro-batch-এর loss-কে ধাপ সংখ্যা দিয়ে ভাগ করলে ফল বড় batch-এর সমান হয়।
import torch
import torch.nn as nn

# ---------- Gradients accumulate ----------
# বাংলা: প্রতিবার backward() করলে grad বাড়তে থাকে (3 → 6 → 9)
w = torch.tensor(2.0, requires_grad=True)
for i in range(3):
    loss = w * 3
    loss.backward()
    print('after backward', i + 1, '-> w.grad =', w.grad.item())   # 3, 6, 9

# ---------- Accumulation equals one big batch ----------
# বাংলা: প্রমাণ: ২টার পাঁচ micro-batch-এর accumulated gradient = পুরো ৮টার এক batch-এর gradient
torch.manual_seed(0)
model = nn.Linear(3, 1)
loss_fn = nn.MSELoss()
X = torch.randn(8, 3)
y = torch.randn(8, 1)

# Full batch gradient
model.zero_grad()
loss_fn(model(X), y).backward()
full_grads = [p.grad.clone() for p in model.parameters()]       # clone() দিয়ে কপি রাখা, যাতে পরে বদলে না যায়

# Four micro-batches of size 2
model.zero_grad()
steps = 4
for xb, yb in zip(X.chunk(steps), y.chunk(steps)):               # chunk(4): ৮টাকে ৪টার খণ্ডে (প্রতিটায় ২)
    loss = loss_fn(model(xb), yb) / steps          # scale the loss
                                                   # loss-কে ধাপ সংখ্যা দিয়ে ভাগ (না হলে তিন গুণ বেশি হতো)
    loss.backward()
accum_grads = [p.grad.clone() for p in model.parameters()]

for full, accum in zip(full_grads, accum_grads):
    print('\nfull batch :', full.flatten())
    print('accumulated:', accum.flatten())
    print('equal      :', torch.allclose(full, accum, atol=1e-6))    # দুটো সমান কিনা (সামান্য ভুল সহ)

# ---------- Training loop pattern ----------
# বাংলা: আসল training loop-এ এভাবে লেখা হয়: ৪ micro-batch পর একবার weight আপডেট
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
accumulation_steps = 4
optimizer.zero_grad()
for i, (xb, yb) in enumerate(zip(X.chunk(8), y.chunk(8))):
    loss = loss_fn(model(xb), yb) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:          # update every 4 micro-batches
                                                   # প্রতি ৪টা micro-batch পর আপডেট
        optimizer.step()
        optimizer.zero_grad()
        print('optimizer step after micro-batch', i + 1)
