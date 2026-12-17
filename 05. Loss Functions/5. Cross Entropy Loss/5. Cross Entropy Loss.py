"""
05. Cross Entropy Loss

Concept:
    nn.CrossEntropyLoss is used for multi-class classification (one correct class).
    It = LogSoftmax + NLLLoss, so:
    - Input : raw logits with shape (N, C)   (do NOT apply softmax yourself)
    - Target: class indices with shape (N,) and dtype long
    loss for one sample = -log( softmax(logits)[true_class] )
"""
# বাংলা ব্যাখ্যা:
#   CrossEntropyLoss একাধিক ক্লাসের (multi-class, সঠিক ক্লাস একটা) classification-এ ব্যবহৃত হয়।
#   এটা = LogSoftmax + NLLLoss।
#   - ইনপুট: কাঁচা logits, shape (N, C), নিজে softmax দেবেন না
#   - লক্ষ্য: ক্লাসের index, shape (N,), dtype long
#   এক নমুনার loss = -log(সঠিক ক্লাসের softmax সম্ভাব্যতা)
import torch
import torch.nn as nn
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.5, 2.5, 0.3],
                       [1.0, 0.2, 3.0]])               # 3 নমুনা × 3 ক্লাস
target = torch.tensor([0, 1, 2])                       # প্রতিটার সঠিক ক্লাস

# ---------- Manual and built-in ----------
log_probs = F.log_softmax(logits, dim=1)
manual = -log_probs[torch.arange(3), target].mean()    # প্রতি row-এর সঠিক ক্লাসের log-probability তুলে সর্বনিম্ন করা
print('manual CE            :', round(manual.item(), 4))
print('nn.CrossEntropyLoss  :', round(nn.CrossEntropyLoss()(logits, target).item(), 4))
print('log_softmax + NLLLoss:', round(F.nll_loss(log_probs, target).item(), 4))
print('per sample           :', [round(v, 4) for v in nn.CrossEntropyLoss(reduction='none')(logits, target).tolist()])

# ---------- Gradient with respect to logits = (softmax - one_hot) / N ----------
# বাংলা: logits-এর gradient = (softmax - one_hot) / N, নিখুঁত সহজ সূত্র
z = logits.clone().requires_grad_(True)
nn.CrossEntropyLoss()(z, target).backward()
manual_grad = (torch.softmax(logits, dim=1) - F.one_hot(target, 3).float()) / 3
print('\ngradient matches (softmax - one_hot) / N:', torch.allclose(z.grad, manual_grad, atol=1e-6))

# ---------- Common mistake: applying softmax before the loss ----------
# বাংলা: সাধারণ ভুল: loss-এর আগে softmax দেওয়া, ফলে softmax দুইবার প্রয়োগ হয় ও loss ভুল হয়
wrong = nn.CrossEntropyLoss()(torch.softmax(logits, dim=1), target)
print('\ncorrect (raw logits)   :', round(nn.CrossEntropyLoss()(logits, target).item(), 4))
print('wrong (after softmax)  :', round(wrong.item(), 4), '(softmax is applied twice)')

# ---------- Target dtype and shape ----------
# বাংলা: ক্লাস index অবশ্যই long (পূর্ণসংখ্যা) হতে হবে, float হলে error
try:
    nn.CrossEntropyLoss()(logits, target.float())
except Exception as err:
    print('\nFloat class indices rejected:', type(err).__name__)

# ---------- Probability targets and label smoothing ----------
# বাংলা: লক্ষ্যও সম্ভাব্যতা (one-hot) আকারে দেওয়া যায়; label_smoothing লেবেলকে নরম করে overfitting কমায়
soft_target = F.one_hot(target, 3).float()
print('\nprobability targets equal index targets:',
      torch.allclose(nn.CrossEntropyLoss()(logits, soft_target), nn.CrossEntropyLoss()(logits, target)))
print('label_smoothing=0.1:', round(nn.CrossEntropyLoss(label_smoothing=0.1)(logits, target).item(), 4))

# ---------- Class weights and ignore_index ----------
# বাংলা: ক্লাসের ওজন (weight) দিয়ে ক্লাস-অসমতা সামলানো; -100 লেবেল প্রথমিকভাবে উপেক্ষিত হয় (ignore_index)
weighted = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 3.0]))
print('\nweighted loss:', round(weighted(logits, target).item(), 4))

padded_target = torch.tensor([0, -100, 2])               # -100 is ignored by default
keep = [0, 2]
print('ignore_index matches loss on remaining samples:',
      torch.allclose(nn.CrossEntropyLoss()(logits, padded_target),
                     nn.CrossEntropyLoss()(logits[keep], target[keep])))

# ---------- Segmentation style shapes: (N, C, H, W) with target (N, H, W) ----------
# বাংলা: ছবি segmentation-এ logits (N, C, H, W), target (N, H, W) হয়, প্রতি pixel-এ ক্লাস বের করা
seg_logits = torch.randn(2, 3, 4, 4)
seg_target = torch.randint(0, 3, (2, 4, 4))
print('\nsegmentation loss:', round(nn.CrossEntropyLoss()(seg_logits, seg_target).item(), 4))
