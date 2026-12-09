# Variational Autoencoders

A VAE learns a latent distribution and optimizes reconstruction plus a regularization term.

```python
import torch

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    return mu + torch.randn_like(std) * std

def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
```

Scale and normalize the KL term consistently with the reconstruction loss and batch reduction.