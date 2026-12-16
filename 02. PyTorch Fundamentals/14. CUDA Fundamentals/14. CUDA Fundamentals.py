"""
14. CUDA Fundamentals

Concept:
    CUDA is NVIDIA's platform for running computation on the GPU.
    PyTorch exposes it through torch.cuda. This script works without a GPU too.
"""
# বাংলা ব্যাখ্যা:
#   CUDA হলো NVIDIA-এর প্ল্যাটফর্ম, যা দিয়ে GPU-তে গণনা চালানো যায়।
#   PyTorch torch.cuda-র মাধ্যমে এটা ব্যবহার করতে দেয়। GPU না থাকলেও এই স্ক্রিপ্ট চলবে।

import torch

print('PyTorch version :', torch.__version__)                 # PyTorch-এর সংস্করণ
print('CUDA available  :', torch.cuda.is_available())         # CUDA GPU পাওয়া গেছে কিনা

if not torch.cuda.is_available():
    # GPU না থাকলে শুধু বার্তা দেখায়
    print('No CUDA GPU detected. Install a CUDA build of PyTorch and NVIDIA drivers to run the rest.')
else:
    print('CUDA version    :', torch.version.cuda)                    # PyTorch যে CUDA সংস্করণে বানানো
    print('cuDNN version   :', torch.backends.cudnn.version())        # cuDNN = NVIDIA-এর deep learning লাইব্রেরি
    print('GPU count       :', torch.cuda.device_count())             # কয়টা GPU আছে
    print('Current device  :', torch.cuda.current_device())           # বর্তমানে কোন GPU (index) ব্যবহার হচ্ছে
    print('GPU name        :', torch.cuda.get_device_name(0))         # প্রথম GPU-এর নাম

    props = torch.cuda.get_device_properties(0)                       # GPU-এর বিস্তারিত তথ্য
    print('Total memory    : {:.1f} GB'.format(props.total_memory / 1024 ** 3))   # মোট VRAM (GB)
    print('Compute capability: {}.{}'.format(props.major, props.minor))          # GPU আর্কিটেকচারের সংস্করণ
    print('Multiprocessors : ', props.multi_processor_count)          # streaming multiprocessor সংখ্যা

    # ---------- Memory ----------
    # বাংলা: GPU মেমরি কতটা ব্যবহার হচ্ছে তা দেখা ও সাফ করা
    x = torch.randn(4096, 4096, device='cuda')
    print('\nAllocated: {:.1f} MB'.format(torch.cuda.memory_allocated() / 1024 ** 2))   # আসলে ব্যবহৃত মেমরি
    print('Reserved : {:.1f} MB'.format(torch.cuda.memory_reserved() / 1024 ** 2))    # PyTorch রিজার্ভ করে রাখা মেমরি
    del x                                            # variable মুছে ফেলা
    torch.cuda.empty_cache()                         # release cached memory
                                                     # cache করা মেমরি সিস্টেমকে ফেরত দেওয়া
    print('After cleanup allocated: {:.1f} MB'.format(torch.cuda.memory_allocated() / 1024 ** 2))

    # ---------- Accurate GPU timing with CUDA events ----------
    # বাংলা: GPU অ্যাসিনক্রোনাস, তাই নির্ভুল সময় মাপতে CUDA event ব্যবহার করা হয়
    a = torch.randn(4096, 4096, device='cuda')
    b = torch.randn(4096, 4096, device='cuda')
    _ = a @ b                                        # warm-up
                                                     # প্রথমবারের ধীর সেটআপ সময় বাদ দেওয়ার জন্য
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()                                   # শুরুর সময় চিহ্নিত
    _ = a @ b
    end.record()                                     # শেষের সময় চিহ্নিত
    torch.cuda.synchronize()                         # wait for the GPU to finish
                                                     # GPU কাজ শেষ করা পর্যন্ত অপেক্ষা
    print('\nmatmul time: {:.2f} ms'.format(start.elapsed_time(end)))   # মিলিসেকেন্ডে সময়

    # ---------- Reproducibility and speed settings ----------
    torch.manual_seed(0)                             # CPU random seed
    torch.cuda.manual_seed_all(0)                    # সব GPU-র random seed (পুনরাবৃত্তিযোগ্য ফলাফলের জন্য)
    torch.backends.cudnn.benchmark = True            # faster for fixed input sizes
                                                     # input size অপরিবর্তিত থাকলে সবচেয়ে দ্রুত algorithm বেছে নেয়
    print('Seeds set, cudnn.benchmark enabled.')
