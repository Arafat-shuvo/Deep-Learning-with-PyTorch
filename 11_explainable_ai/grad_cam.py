"""Grad-CAM for a pretrained ResNet-18 on a CIFAR-10 test image."""
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_example():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN.flatten().tolist(), STD.flatten().tolist()),
    ])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    image, label = dataset[0]
    return image.unsqueeze(0).to(DEVICE), label


def denormalize(tensor):
    mean, std = MEAN.to(tensor.device), STD.to(tensor.device)
    return (tensor * std + mean).clamp(0, 1)


class GradCAM:
    """Capture activations and gradients from a selected convolutional layer."""
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, input_tensor, class_index=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)  # [batch, number_of_classes]
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        score = logits[:, class_index].sum()
        score.backward()

        # Global-average-pool gradients over the feature-map height and width.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return logits.detach(), cam.detach(), class_index

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def main():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(DEVICE).eval()
    image, dataset_label = load_example()
    explainer = GradCAM(model, model.layer4[-1])
    try:
        logits, cam, predicted = explainer(image)
    finally:
        explainer.close()

    original = denormalize(image).squeeze(0).permute(1, 2, 0).cpu().numpy()
    heatmap = cam.squeeze().cpu().numpy()
    plt.figure(figsize=(12, 4))
    for index, (title, shown) in enumerate([
        ("Input image", original),
        ("Grad-CAM heatmap", heatmap),
        ("Overlay", original),
    ], start=1):
        plt.subplot(1, 3, index)
        if index == 2:
            plt.imshow(shown, cmap="jet")
        elif index == 3:
            plt.imshow(shown)
            plt.imshow(heatmap, cmap="jet", alpha=0.4)
        else:
            plt.imshow(shown)
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("grad_cam_result.png", dpi=160)
    print(f"Predicted class index: {predicted}; CIFAR-10 label index: {dataset_label}")
    print(f"Saved grad_cam_result.png on {DEVICE}.")


if __name__ == "__main__":
    main()
