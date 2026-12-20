# Explainable AI (XAI) with PyTorch

This module demonstrates three complementary explanation approaches on a pretrained ResNet-18 and a small CIFAR-10 example:

1. **Grad-CAM** — class-specific spatial localization from the gradients flowing into a convolutional feature map.
2. **Integrated Gradients (IG)** — input attribution accumulated along a baseline-to-input path.
3. **SHAP KernelExplainer** — model-agnostic Shapley-value approximations using a deliberately low-dimensional image representation.

These methods explain aspects of a model's behavior; they do **not** prove that a prediction is correct, reveal causal reasoning, or establish clinical validity.

## Environment

Python 3.10+ is recommended. Install a PyTorch build appropriate for your CPU/CUDA setup first from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
```

The first run downloads pretrained ResNet-18 weights and CIFAR-10. Internet access is required for these downloads. All examples run on CPU; CUDA is used automatically when available.

## Run

From the repository root:

```bash
python 11_explainable_ai/grad_cam.py
python 11_explainable_ai/integrated_gradients.py
python 11_explainable_ai/shap_kernel.py
```

Each script saves a PNG in the current working directory:
- `grad_cam_result.png`: original image, Grad-CAM heatmap, and overlay.
- `integrated_gradients_result.png`: original image and absolute attribution map.
- `shap_result.png`: coarse image regions ranked by mean absolute SHAP value.

## Concepts and interpretation

### Interpretability vs explainability
Interpretability describes how directly a model's operation can be understood. Explainability methods provide post-hoc evidence about a trained model's behavior. A local explanation concerns one input/prediction; a global explanation summarizes behavior across a representative dataset.

### Grad-CAM
For target class score (y^c) and convolutional feature maps (A^k), Grad-CAM computes channel weights:

`alpha_k^c = (1/Z) sum_{i,j} d y^c / d A^k_{ij}`

The coarse localization map is:

`L_Grad-CAM^c = ReLU(sum_k alpha_k^c A^k)`

The map is upsampled and overlaid on the input. It indicates regions that positively influence the selected class score at the chosen layer; it is not a segmentation mask.

### Integrated Gradients
For input (x), baseline (x'), and model score (F):

`IG_i(x) = (x_i - x'_i) * integral_0^1 dF(x' + a(x-x'))/dx_i da`

The implementation approximates the integral with a finite number of steps. Results depend on the baseline and target score. Completeness is approximate due to numerical integration.

### SHAP
SHAP attributes a prediction to input features using Shapley-value ideas. KernelExplainer is model-agnostic but can be expensive. The example averages pixels into a 4×4 grid before explanation to keep the feature count small. These coarse region attributions are approximate and depend on the background distribution and feature-removal masker.

## Choosing a method

| Method | Best use | Important limitation |
|---|---|---|
| Grad-CAM | Spatial evidence in CNN feature maps | Layer-dependent, coarse, class-specific |
| Integrated Gradients | Pixel/input attribution for differentiable models | Baseline- and step-dependent |
| SHAP KernelExplainer | Model-agnostic feature attribution | Computationally expensive; masker/background-sensitive |

Do not compare explanation maps as if they were accuracy scores. Evaluate predictive performance separately (e.g., patient-independent macro-F1/AUROC for classification), and assess explanation stability, faithfulness, and domain relevance where appropriate. For medical imaging, explanations are research aids—not a substitute for expert review or clinical validation.

## Reproducibility and troubleshooting

- A fixed seed is set in each script. Exact results can still vary across hardware, library versions, and nondeterministic kernels.
- Images are normalized using the ImageNet statistics expected by the pretrained weights.
- If CIFAR-10 or pretrained weights cannot download, check network access or download them in advance.
- SHAP is the slowest example. It intentionally uses a small sample and a 4×4 region representation; increase the feature resolution only if you can afford the additional evaluations.
- If a package API changes, check the linked official documentation.

## References

- Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- [Captum documentation — Integrated Gradients](https://captum.ai/api/integrated_gradients.html).
- Lundberg and Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
- [SHAP documentation](https://shap.readthedocs.io/).
- [Torchvision models](https://pytorch.org/vision/stable/models.html).
