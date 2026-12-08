"""
14. CUDA Fundamentals

Concept:
    CUDA is NVIDIA's platform for running computation on the GPU.
    PyTorch exposes it through torch.cuda. This script works without a GPU too.
"""
import torch

print('PyTorch version :', torch.__version__)
print('CUDA available  :', torch.cuda.is_available())

if not torch.cuda.is_available():
    print('No CUDA GPU detected. Install a CUDA build of PyTorch and NVIDIA drivers to run the rest.')
else:
    print('CUDA version    :', torch.version.cuda)
    print('cuDNN version   :', torch.backends.cudnn.version())
    print('GPU count       :', torch.cuda.device_count())
    print('Current device  :', torch.cuda.current_device())
    print('GPU name        :', torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)
    print('Total memory    : {:.1f} GB'.format(props.total_memory / 1024 ** 3))
    print('Compute capability: {}.{}'.format(props.major, props.minor))
    print('Multiprocessors : ', props.multi_processor_count)

    # ---------- Memory ----------
    x = torch.randn(4096, 4096, device='cuda')
    print('\nAllocated: {:.1f} MB'.format(torch.cuda.memory_allocated() / 1024 ** 2))
    print('Reserved : {:.1f} MB'.format(torch.cuda.memory_reserved() / 1024 ** 2))
    del x
    torch.cuda.empty_cache()                         # release cached memory
    print('After cleanup allocated: {:.1f} MB'.format(torch.cuda.memory_allocated() / 1024 ** 2))

    # ---------- Accurate GPU timing with CUDA events ----------
    a = torch.randn(4096, 4096, device='cuda')
    b = torch.randn(4096, 4096, device='cuda')
    _ = a @ b                                        # warm-up
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    _ = a @ b
    end.record()
    torch.cuda.synchronize()                         # wait for the GPU to finish
    print('\nmatmul time: {:.2f} ms'.format(start.elapsed_time(end)))

    # ---------- Reproducibility and speed settings ----------
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True            # faster for fixed input sizes
    print('Seeds set, cudnn.benchmark enabled.')
