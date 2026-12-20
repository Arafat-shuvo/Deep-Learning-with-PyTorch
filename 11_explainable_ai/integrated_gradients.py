"""Integrated Gradients with Captum for a pretrained ResNet-18."""
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, models, transforms
from captum.attr import IntegratedGradients

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def main():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    image, label = dataset[0]
    image = image.unsqueeze(0).to(DEVICE)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(DEVICE).eval()
    with torch.no_grad():
        prediction = int(model(image).argmax(dim=1).item())

    # A black image in normalized input space is represented by -mean/std.
    baseline = torch.zeros_like(image)
    for channel in range(3):
        baseline[:, channel] = -MEAN[channel] / STD[channel]

    ig = IntegratedGradients(model)
    attribution, convergence_delta = ig.attribute(
        image,
        baselines=baseline,
        target=prediction,
        n_steps=64,
        method="gausslegendre",
        return_convergence_delta=True,
    )

    # Sum absolute channel attributions to obtain a 2-D visualization.
    attribution_map = attribution.abs().sum(dim=1).squeeze().detach().cpu().numpy()
    attribution_map /= attribution_map.max() + 1e-8
    display = (image.squeeze(0).detach().cpu() * torch.tensor(STD).view(3, 1, 1)
               + torch.tensor(MEAN).view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(display)
    axes[0].set_title(f"Input (predicted class {prediction})")
    axes[1].imshow(attribution_map, cmap="inferno")
    axes[1].set_title("Integrated Gradients |attribution|")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig("integrated_gradients_result.png", dpi=160)
    print(f"CIFAR-10 target label index: {label}")
    print(f"Convergence delta: {convergence_delta.detach().cpu().numpy()}")
    print(f"Saved integrated_gradients_result.png on {DEVICE}.")


if __name__ == "__main__":
    main()
