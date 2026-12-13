"""Configurable 3D U-Net for volumetric segmentation."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class ConvBlock3D(nn.Module):
    """Two Conv3d-BatchNorm-ReLU layers."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UNet3D(nn.Module):
    """3D U-Net. Input/output tensors use (N,C,D,H,W) layout.

    Args:
        in_channels: Number of input modalities/channels.
        num_classes: Number of output segmentation classes (logits).
        base_channels: Width of the first encoder stage.
    """
    def __init__(self, in_channels: int = 4, num_classes: int = 4,
                 base_channels: int = 16):
        super().__init__()
        if min(in_channels, num_classes, base_channels) < 1:
            raise ValueError("in_channels, num_classes and base_channels must be positive")
        c = base_channels
        self.enc1 = ConvBlock3D(in_channels, c)
        self.enc2 = ConvBlock3D(c, c * 2)
        self.enc3 = ConvBlock3D(c * 2, c * 4)
        self.bottleneck = ConvBlock3D(c * 4, c * 8)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock3D(c * 8, c * 4)
        self.up2 = nn.ConvTranspose3d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock3D(c * 4, c * 2)
        self.up1 = nn.ConvTranspose3d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock3D(c * 2, c)
        self.head = nn.Conv3d(c, num_classes, kernel_size=1)

    @staticmethod
    def _match_size(x, reference):
        if x.shape[2:] != reference.shape[2:]:
            x = F.interpolate(x, size=reference.shape[2:], mode="trilinear", align_corners=False)
        return x

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"Expected (N,C,D,H,W), got {tuple(x.shape)}")
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat((self._match_size(self.up3(b), e3), e3), dim=1))
        d2 = self.dec2(torch.cat((self._match_size(self.up2(d3), e2), e2), dim=1))
        d1 = self.dec1(torch.cat((self._match_size(self.up1(d2), e1), e1), dim=1))
        return self.head(d1)
