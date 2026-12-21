# 3D U-Net

This implementation is a volumetric encoder-decoder using Conv3D blocks, max-pooling, transposed-convolution upsampling, and concatenated skip connections.

## Architecture

    Input (N, Cin, D, H, W)
      -> Encoder 1: C
      -> MaxPool3D -> Encoder 2: 2C
      -> MaxPool3D -> Encoder 3: 4C
      -> MaxPool3D -> Bottleneck: 8C
      -> UpConv + Skip(Encoder 3) -> Decoder 3: 4C
      -> UpConv + Skip(Encoder 2) -> Decoder 2: 2C
      -> UpConv + Skip(Encoder 1) -> Decoder 1: C
      -> 1x1x1 Conv3D -> logits (N, num_classes, D, H, W)

Each stage contains two 3x3x3 Conv3D-BatchNorm-ReLU layers. Upsampled feature maps are interpolated to the corresponding skip tensor size when odd input dimensions cause rounding differences.

## Example

    import torch
    from medical_imaging.models import UNet3D
    model = UNet3D(in_channels=4, num_classes=4, base_channels=8)
    logits = model(torch.randn(1, 4, 32, 64, 64))
    assert logits.shape == (1, 4, 32, 64, 64)

The model returns raw logits; apply a task-appropriate loss and softmax only for inference/visualization. Memory use grows quickly with 3D volume size; start with small patches and base_channels=8 or 16.
