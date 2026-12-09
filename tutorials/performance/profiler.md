# PyTorch Profiler

The profiler helps identify expensive operators and input pipeline bottlenecks.

```python
import torch
from torch.profiler import profile, ProfilerActivity
activities = [ProfilerActivity.CPU]
if torch.cuda.is_available():
    activities.append(ProfilerActivity.CUDA)
with profile(activities=activities, record_shapes=True) as prof:
    output = model(batch)
print(prof.key_averages().table(sort_by="self_cpu_time_total"))
```

Profile representative steps and account for warm-up iterations.