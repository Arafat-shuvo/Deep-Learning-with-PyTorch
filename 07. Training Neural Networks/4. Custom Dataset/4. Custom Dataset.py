"""
04. Custom Dataset

Concept:
    When data does not fit in a tensor (files, images, text, on-the-fly generation)
    write your own class that inherits from torch.utils.data.Dataset and defines:
    - __init__    : store paths / load metadata
    - __len__     : number of samples
    - __getitem__ : return ONE sample (usually a tuple of tensors)
"""
import csv
import os
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset


# ---------- 1. In-memory dataset with a transform ----------
class CircleDataset(Dataset):
    def __init__(self, n, train=True, noise=0.0, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.X = torch.randn(n, 2, generator=g)
        self.y = ((self.X ** 2).sum(dim=1) > 1.5).long()
        self.train = train
        self.noise = noise

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.train and self.noise > 0:                   # augmentation only while training
            x = x + self.noise * torch.randn_like(x)
        return x, self.y[idx]


ds = CircleDataset(100, train=True, noise=0.1)
print('length:', len(ds))
print('sample 0:', ds[0])
print('same sample twice differs because of noise:', not torch.equal(ds[0][0], ds[0][0]))

loader = DataLoader(ds, batch_size=16, shuffle=True)
xb, yb = next(iter(loader))
print('batch shapes:', tuple(xb.shape), tuple(yb.shape))


# ---------- 2. Dataset that reads a CSV file ----------
class CSVDataset(Dataset):
    def __init__(self, path):
        rows = []
        with open(path, newline='') as f:
            reader = csv.reader(f)
            next(reader)                                    # skip the header
            for row in reader:
                rows.append([float(v) for v in row])
        data = torch.tensor(rows)
        self.X = data[:, :-1]
        self.y = data[:, -1].long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, 'data.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x1', 'x2', 'label'])
        for i in range(8):
            writer.writerow([i * 0.5, i * 0.25, i % 2])
    csv_ds = CSVDataset(path)
    print('\nCSV dataset length:', len(csv_ds), '| sample 3:', csv_ds[3])


# ---------- 3. Lazy loading: build each sample only when requested ----------
class LazyImageDataset(Dataset):
    """Pretends to read an image from disk inside __getitem__."""

    def __init__(self, n, transform=None):
        self.n = n
        self.transform = transform

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.n:
            raise IndexError('index out of range')
        g = torch.Generator().manual_seed(idx)             # a fixed fake image per index
        image = torch.rand(3, 8, 8, generator=g)
        if self.transform:
            image = self.transform(image)
        return image, idx % 10


def normalize(img):
    return (img - 0.5) / 0.5


img_ds = LazyImageDataset(20, transform=normalize)
image, label = img_ds[5]
print('\nimage shape:', tuple(image.shape), '| label:', label, '| value range: [{:.2f}, {:.2f}]'.format(image.min(), image.max()))
for images, labels in DataLoader(img_ds, batch_size=8):
    print('image batch:', tuple(images.shape), '| labels:', labels.tolist())
    break


# ---------- 4. IterableDataset for streams ----------
class CountingStream(IterableDataset):
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield torch.tensor([float(i)]), i


print('\nstreamed batches:')
for xb, yb in DataLoader(CountingStream(7), batch_size=3):
    print(' ', xb.flatten().tolist(), yb.tolist())
