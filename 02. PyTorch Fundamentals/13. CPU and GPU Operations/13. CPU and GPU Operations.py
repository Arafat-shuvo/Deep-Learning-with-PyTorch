"""
13. CPU and GPU Operations

Concept:
    Tensors live on a device (cpu or cuda). Operations need all tensors on the
    same device. Use .to(device) to move data and models.
"""
# বাংলা ব্যাখ্যা:
#   Tensor একটা device-এ (cpu অথবা cuda/GPU) থাকে। একটা অপারেশনে সব tensor একই device-এ থাকতে হবে।
#   .to(device) দিয়ে ডেটা ও মডেল এক device থেকে অন্য device-এ নেওয়া যায়।

import time

import torch

# ---------- Choose a device ----------
# বাংলা: GPU থাকলে cuda, না থাকলে cpu বেছে নেওয়া হয়
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

# ---------- Create tensors on a device ----------
cpu_tensor = torch.randn(3, 3)
print('\ncpu_tensor device:', cpu_tensor.device)      # ডিফল্টে cpu

gpu_tensor = cpu_tensor.to(device)                   # copy to the chosen device
                                                      # বেছে নেওয়া device-এ কপি করে পাঠানো
print('after .to(device):', gpu_tensor.device)
direct = torch.randn(3, 3, device=device)            # created directly on the device
                                                      # সরাসরি device-এই তৈরি (কপির খরচ লাগে না)
print('created on device:', direct.device)

# ---------- Move a model ----------
# বাংলা: মডেলকেও একই device-এ নিতে হয়, নইলে ডেটা ও মডেল আলাদা device-এ থাকলে error আসে
model = torch.nn.Linear(3, 1).to(device)
print('model parameters on:', next(model.parameters()).device)
out = model(gpu_tensor)

# ---------- Back to CPU (required for NumPy) ----------
# বাংলা: NumPy শুধু CPU-তে চলে; তাই detach() (gradient সংযোগ কাটা) → cpu() → numpy() ক্রমে রূপান্তর
result = out.detach().cpu().numpy()
print('\nnumpy result shape:', result.shape)

# ---------- Mixed devices cause an error ----------
# বাংলা: cpu ও cuda tensor একসাথে যোগ করলে RuntimeError (GPU থাকলেই দেখানো হয়)
if device.type == 'cuda':
    try:
        torch.randn(2, 2) + torch.randn(2, 2, device='cuda')
    except RuntimeError as e:
        print('\nDevice mismatch error caught.')

# ---------- CPU vs GPU speed ----------
# বাংলা: বড় matrix গুণের সময় মাপার ফাংশন
def time_matmul(dev, n=2000):
    a = torch.randn(n, n, device=dev)
    b = torch.randn(n, n, device=dev)
    _ = a @ b                                         # warm-up
                                                      # প্রথমবার ধীর চলে (সেটআপ সময়), তাই আগে একবার চালিয়ে নেওয়া
    if dev.type == 'cuda':
        torch.cuda.synchronize()                      # GPU runs asynchronously
                                                      # GPU অ্যাসিঙ্ক্রোনাসি, তাই সময় নেওয়ার আগে শেষ হওয়ার অপেক্ষা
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
