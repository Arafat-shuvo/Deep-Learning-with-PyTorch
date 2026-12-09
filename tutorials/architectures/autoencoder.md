# Simple Autoencoder

An autoencoder learns a compressed representation by reconstructing its input.

```python
import torch.nn as nn
class Autoencoder(nn.Module):
    def __init__(self, features, latent):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, latent), nn.ReLU())
        self.decoder = nn.Linear(latent, features)
    def forward(self, x):
        return self.decoder(self.encoder(x))
```

Train with a reconstruction objective and evaluate reconstruction quality on held-out data.