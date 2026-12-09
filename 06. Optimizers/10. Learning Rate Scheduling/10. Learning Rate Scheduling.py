"""
10. Learning Rate Scheduling

Concept:
    A scheduler changes the learning rate during training: large steps early,
    smaller steps later for fine convergence.
    Order inside the loop:  optimizer.step()  first, then scheduler.step().
    Most schedulers step once per epoch. OneCycleLR steps once per batch.
"""
import math

import torch
import torch.nn as nn
from torch.optim import lr_scheduler


def lr_curve(make_scheduler, epochs=10, lr=0.1):
    param = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=lr)
    scheduler = make_scheduler(optimizer)
    values = []
    for _ in range(epochs):
        values.append(round(optimizer.param_groups[0]['lr'], 5))
        optimizer.step()
        scheduler.step()
    return values


# ---------- Built-in schedulers ----------
print('learning rate for 10 epochs, starting at 0.1\n')

print('StepLR (x0.5 every 3 epochs):')
print(' ', lr_curve(lambda o: lr_scheduler.StepLR(o, step_size=3, gamma=0.5)))

print('MultiStepLR (x0.1 at epochs 4 and 8):')
print(' ', lr_curve(lambda o: lr_scheduler.MultiStepLR(o, milestones=[4, 8], gamma=0.1)))

print('ExponentialLR (x0.8 every epoch):')
print(' ', lr_curve(lambda o: lr_scheduler.ExponentialLR(o, gamma=0.8)))

print('CosineAnnealingLR (T_max = 10):')
print(' ', lr_curve(lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=10)))

print('LinearLR (warm up from 10% to 100% over 5 epochs):')
print(' ', lr_curve(lambda o: lr_scheduler.LinearLR(o, start_factor=0.1, end_factor=1.0, total_iters=5)))

# ---------- Custom rule with LambdaLR: warmup then cosine decay ----------
def warmup_cosine(epoch, warmup=3, total=10):
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


print('LambdaLR (warmup 3 epochs, then cosine):')
print(' ', lr_curve(lambda o: lr_scheduler.LambdaLR(o, lr_lambda=warmup_cosine)))

# ---------- OneCycleLR (steps per batch) ----------
print('OneCycleLR (max_lr = 0.1, 10 steps):')
print(' ', lr_curve(lambda o: lr_scheduler.OneCycleLR(o, max_lr=0.1, total_steps=10, cycle_momentum=False)))

# ---------- ReduceLROnPlateau: reacts to the validation loss ----------
param = nn.Parameter(torch.zeros(1))
optimizer = torch.optim.SGD([param], lr=0.1)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
val_losses = [1.0, 0.8, 0.7, 0.7, 0.7, 0.7, 0.7, 0.6, 0.6, 0.6]
print('\nReduceLROnPlateau (factor 0.5, patience 2):')
for epoch, val_loss in enumerate(val_losses, start=1):
    optimizer.step()
    scheduler.step(val_loss)                               # pass the metric
    print('  epoch {:2d} | val loss {:.1f} | lr {:.4f}'.format(epoch, val_loss, optimizer.param_groups[0]['lr']))

# ---------- Typical training loop ----------
model = nn.Linear(2, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
X, y = torch.randn(32, 2), torch.randn(32, 1)
print('\ntraining loop with StepLR:')
for epoch in range(5):
    optimizer.zero_grad()
    loss = nn.functional.mse_loss(model(X), y)
    loss.backward()
    optimizer.step()                                       # 1. update weights
    scheduler.step()                                       # 2. then update the learning rate
    print('  epoch {} | loss {:.4f} | next lr {}'.format(epoch + 1, loss.item(), scheduler.get_last_lr()[0]))
