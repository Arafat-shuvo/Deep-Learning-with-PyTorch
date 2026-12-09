# A Minimal U-Net

U-Net combines an encoder, a decoder, and skip connections for dense prediction.

```python
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)
```

This is the reusable convolution block only; a complete U-Net also needs downsampling, upsampling, and skip-connection paths.