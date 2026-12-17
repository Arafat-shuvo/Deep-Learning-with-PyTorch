"""
10. torch.no_grad()

Concept:
    Inside torch.no_grad() PyTorch does not build the computational graph.
    Use it for:
    - inference and evaluation (saves memory and time)
    - manual weight updates that must not be tracked
"""
# বাংলা ব্যাখ্যা:
#   torch.no_grad()-এর ভেতরে PyTorch computational graph বানায় না।
#   ব্যবহার: ১) inference/evaluation-এ (মেমরি ও সময় বাঁচে)
#            ২) হাতে weight আপডেট করার সময়, যা tracked হওয়া উচিত নয়।
import torch
import torch.nn as nn

# ---------- Tracking on and off ----------
x = torch.tensor([1.0, 2.0], requires_grad=True)

y = x * 2
print('normal       : requires_grad =', y.requires_grad, '| grad_fn =', y.grad_fn)    # সাধারণ: tracked

with torch.no_grad():
    z = x * 2
print('in no_grad   : requires_grad =', z.requires_grad, '| grad_fn =', z.grad_fn)   # ভেতরে: tracked নয় (False, None)

# ---------- As a decorator for inference ----------
# বাংলা: decorator হিসেবে বসালে পুরো ফাংশনটাই no_grad-এ চলে
model = nn.Linear(2, 1)

@torch.no_grad()
def predict(m, inputs):
    return m(inputs)

out = predict(model, torch.ones(1, 2))
print('\nprediction requires_grad:', out.requires_grad)

# ---------- Manual weight update ----------
# বাংলা: leaf tensor-এ in-place পরিবর্তন tracked অপারেশনে করলে error; no_grad-এর ভেতরে করলে ঠিক
w = torch.tensor(1.0, requires_grad=True)
loss = (w * 3 - 6) ** 2
loss.backward()                                    # dL/dw = 2 * (3 - 6) * 3 = -18

try:
    w -= 0.1 * w.grad                              # tracked in-place op on a leaf
                                                   # এখানে error আসবে
except RuntimeError as err:
    print('\nWithout no_grad:', err)

with torch.no_grad():
    w -= 0.1 * w.grad                              # allowed and not tracked
                                                   # এখানে ঠিক আছে, tracked হয় না
print('After update inside no_grad: w =', w.item(), '(1 - 0.1 * -18 = 2.8)')

# ---------- Other ways to switch gradients off ----------
print('\ngrad enabled by default:', torch.is_grad_enabled())
with torch.set_grad_enabled(False):                # শর্ত দিয়ে চালু/বন্ধ করার উপায়
    print('inside set_grad_enabled(False):', torch.is_grad_enabled())

with torch.inference_mode():                       # even faster, for pure inference
                                                   # আরও দ্রুত, শুধু inference-এর জন্য
    r = model(torch.ones(1, 2))
print('inference_mode output requires_grad:', r.requires_grad)

# ---------- Evaluation loop pattern ----------
# model.eval()        -> changes layer behavior (Dropout, BatchNorm)
# torch.no_grad()     -> stops gradient tracking
# They do different things, so use both when evaluating:
# বাংলা: eval() layer-এর আচরণ বদলায় (Dropout/BatchNorm), no_grad() gradient বন্ধ করে। দুটো আলাদা কাজ, তাই evaluation-এ দুটোই লাগে।
model.eval()
with torch.no_grad():
    preds = model(torch.randn(5, 2))
print('\nevaluated', preds.shape[0], 'samples without building a graph')
model.train()                                      # আবার training mode-এ ফেরা
