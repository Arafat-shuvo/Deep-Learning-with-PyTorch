"""
13. CPU and GPU Operations

Concept:
    Tensors live on a device (cpu or cuda). Operations need all tensors on the
    same device. Use .to(device) to move data and models.
"""
import time

import torch

# ---------- Choose a device ----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

# ---------- Create tensors on a device ----------
cpu_tensor = torch.randn(3, 3)
print('\ncpu_tensor device:', cpu_tensor.device)

gpu_tensor = cpu_tensor.to(device)                   # copy to the chosen device
print('after .to(device):', gpu_tensor.device)
direct = torch.randn(3, 3, device=device)            # created directly on the device
print('created on device:', direct.device)

# ---------- Move a model ----------
model = torch.nn.Linear(3, 1).to(device)
print('model parameters on:', next(model.parameters()).device)
out = model(gpu_tensor)

# ---------- Back to CPU (required for NumPy) ----------
result = out.detach().cpu().numpy()
print('\nnumpy result shape:', result.shape)

# ---------- Mixed devices cause an error ----------
if device.type == 'cuda':
    try:
        torch.randn(2, 2) + torch.randn(2, 2, device='cuda')
    except RuntimeError as e:
        print('\nDevice mismatch error caught.')

# ---------- CPU vs GPU speed ----------
def time_matmul(dev, n=2000):
    a = torch.randn(n, n, device=dev)
    b = torch.randn(n, n, device=dev)
    _ = a @ b                                         # warm-up
    if dev.type == 'cuda':
        torch.cuda.synchronize()                      # GPU runs asynchronously
    start = time.perf_counter()
    _ = a @ b
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter() - start

print('\nCPU matmul time: {:.4f}s'.format(time_matmul(torch.device('cpu'))))
if torch.cuda.is_available():
    print('GPU matmul time: {:.4f}s'.format(time_matmul(torch.device('cuda'))))
else:
    print('No GPU found, skipping GPU timing.')
