"""
12. Model Saving and Loading

Concept:
    Recommended: save the state_dict (a dictionary of the parameters), not the whole model.
        torch.save(model.state_dict(), path)
        model.load_state_dict(torch.load(path))
    For resuming training, save a checkpoint with the optimizer state and the epoch too.
    Call model.eval() after loading when you want to run inference.
"""
import os
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_model():
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))


torch.manual_seed(0)
X = torch.randn(256, 2)
y = ((X ** 2).sum(dim=1) > 1.5).long()

model = make_model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(1, 21):
    optimizer.zero_grad()
    loss = F.cross_entropy(model(X), y)
    loss.backward()
    optimizer.step()

print('state_dict keys:', list(model.state_dict().keys()))

# A temporary folder keeps the repository clean
with tempfile.TemporaryDirectory() as folder:
    # ---------- 1. Save and load the weights ----------
    weights_path = os.path.join(folder, 'model_weights.pth')
    torch.save(model.state_dict(), weights_path)

    loaded = make_model()                                    # same architecture first
    loaded.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    loaded.eval()
    model.eval()
    with torch.no_grad():
        same = torch.allclose(model(X), loaded(X))
    print('\nloaded model gives identical outputs:', same)
    print('file size: {} bytes'.format(os.path.getsize(weights_path)))

    # ---------- 2. Checkpoint to resume training ----------
    checkpoint_path = os.path.join(folder, 'checkpoint.pth')
    torch.save({
        'epoch': 20,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
    }, checkpoint_path)

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    resumed_model = make_model()
    resumed_opt = torch.optim.Adam(resumed_model.parameters(), lr=0.01)
    resumed_model.load_state_dict(ckpt['model_state_dict'])
    resumed_opt.load_state_dict(ckpt['optimizer_state_dict'])
    start_epoch = ckpt['epoch'] + 1
    print('\nresuming from epoch', start_epoch, '| saved loss {:.4f}'.format(ckpt['loss']))

    resumed_model.train()
    for epoch in range(start_epoch, start_epoch + 5):
        resumed_opt.zero_grad()
        loss = F.cross_entropy(resumed_model(X), y)
        loss.backward()
        resumed_opt.step()
    print('loss after 5 more epochs: {:.4f}'.format(loss.item()))

    # ---------- 3. Loading into a model with a different head ----------
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    new_model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 5))   # 5 outputs now
    backbone = {k: v for k, v in state.items() if k.startswith('0.')}          # keep the first layer only
    result = new_model.load_state_dict(backbone, strict=False)
    print('\nmissing keys (stay randomly initialized):', result.missing_keys)
    print('first layer copied:', torch.equal(new_model[0].weight, model[0].weight))

    # ---------- 4. Saving the whole model (less safe) ----------
    full_path = os.path.join(folder, 'full_model.pth')
    torch.save(model, full_path)
    full = torch.load(full_path, weights_only=False)         # needs the original class definition
    print('\nfull model loaded:', type(full).__name__)
    print('Only use weights_only=False with files you created or fully trust.')

# ---------- 5. Moving between devices ----------
# torch.load(path, map_location='cpu')      load GPU-trained weights on a CPU machine
# model.to('cuda')                            move the loaded model to the GPU afterwards
print('\nTip: save the best model by validation loss, and keep the architecture code with it.')
