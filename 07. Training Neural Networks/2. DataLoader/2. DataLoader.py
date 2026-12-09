"""
02. DataLoader

Concept:
    DataLoader wraps a Dataset and gives you mini-batches in a loop.
    Important arguments:
    - batch_size : samples per batch
    - shuffle    : reshuffle the data every epoch (use True for training)
    - drop_last  : drop the final incomplete batch
    - num_workers: parallel worker processes for loading (0 = main process)
    - collate_fn : how samples are combined into a batch
    - generator  : makes the shuffling reproducible
"""
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset

X = torch.arange(10).float().unsqueeze(1)
y = torch.arange(10)
dataset = TensorDataset(X, y)

# ---------- Basic iteration ----------
loader = DataLoader(dataset, batch_size=4)
print('number of batches:', len(loader))                    # ceil(10 / 4) = 3
for i, (xb, yb) in enumerate(loader):
    print('batch {} | x shape {} | labels {}'.format(i, tuple(xb.shape), yb.tolist()))

# ---------- drop_last ----------
loader = DataLoader(dataset, batch_size=4, drop_last=True)
print('\nwith drop_last=True batches:', len(loader), '(the incomplete batch of 2 is skipped)')

# ---------- shuffle ----------
loader = DataLoader(dataset, batch_size=5, shuffle=True)
for epoch in range(2):
    order = [yb.tolist() for _, yb in loader]
    print('shuffled epoch {}: {}'.format(epoch + 1, order))

# ---------- Reproducible shuffling ----------
def first_batch(seed):
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=5, shuffle=True, generator=gen)
    return next(iter(loader))[1].tolist()


print('\nsame seed, same order:', first_batch(0) == first_batch(0))
print('different seed         :', first_batch(0) == first_batch(1))

# ---------- Typical training settings ----------
train_loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0, pin_memory=False)
val_loader = DataLoader(dataset, batch_size=8, shuffle=False)      # never shuffle validation data
print('\ntrain batches:', len(train_loader), '| val batches:', len(val_loader))
print('batch size 1 and the dataset size:', len(DataLoader(dataset, batch_size=1)), len(dataset))

# ---------- Custom collate_fn: variable-length sequences ----------
sequences = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6]), torch.tensor([7, 8, 9, 10])]


def collate_pad(batch):
    lengths = torch.tensor([len(seq) for seq in batch])
    padded = pad_sequence(batch, batch_first=True, padding_value=0)
    return padded, lengths


seq_loader = DataLoader(sequences, batch_size=2, collate_fn=collate_pad)     # a list works as a dataset
for padded, lengths in seq_loader:
    print('\npadded batch:\n', padded, '\nlengths:', lengths.tolist())

# ---------- A typical loop ----------
total = 0
for xb, yb in train_loader:
    total += xb.size(0)
print('\nsamples seen in one epoch:', total)
