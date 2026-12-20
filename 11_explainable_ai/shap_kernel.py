"""Model-agnostic SHAP KernelExplainer on coarse image-region features.

The 4x4 grid is intentional: Kernel SHAP cost grows quickly with feature count.
"""
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import shap
from torchvision import datasets, models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GRID = 4


def main():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN.flatten().tolist(), STD.flatten().tolist()),
    ])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    image, label = dataset[0]
    image = image.unsqueeze(0).to(DEVICE)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(DEVICE).eval()
    with torch.no_grad():
        target_class = int(model(image).argmax(dim=1).item())

    # Explain 4x4 region means (48 features), not all 150,528 image values.
    pooled = F.adaptive_avg_pool2d(image, (GRID, GRID)).detach().cpu().numpy().reshape(1, -1)
    background = np.zeros((1, pooled.shape[1]), dtype=np.float32)

    def predict_region_features(features):
        """Reconstruct a coarse normalized image from flattened RGB grid values."""
        array = np.asarray(features, dtype=np.float32)
        batch = torch.from_numpy(array.reshape(-1, 3, GRID, GRID)).to(DEVICE)
        reconstructed = F.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            probabilities = model(reconstructed).softmax(dim=1)
        return probabilities[:, target_class].cpu().numpy()

    explainer = shap.KernelExplainer(predict_region_features, background)
    # 2*M+1 is a small, bounded budget for this 48-feature demonstration.
    values = explainer.shap_values(pooled, nsamples=2 * pooled.shape[1] + 1)
    if isinstance(values, list):
        values = values[0]
    attribution = np.asarray(values).reshape(3, GRID, GRID)
    region_importance = np.abs(attribution).mean(axis=0)

    original = (image.squeeze(0).detach().cpu() * STD.squeeze(0)
                + MEAN.squeeze(0)).clamp(0, 1).permute(1, 2, 0).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(original)
    axes[0].set_title(f"Input (predicted class {target_class})")
    axes[1].imshow(original)
    axes[1].imshow(region_importance, cmap="magma", alpha=0.65,
                   extent=(0, 224, 224, 0), interpolation="nearest")
    axes[1].set_title("Coarse SHAP region importance")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig("shap_result.png", dpi=160)
    print(f"CIFAR-10 target label index: {label}")
    print("Saved shap_result.png. Attributions are approximate and masker-dependent.")


if __name__ == "__main__":
    main()
