# Experiment Configuration

Keep hyperparameters in a structured configuration so runs are reproducible.

```python
from dataclasses import dataclass

@dataclass
class TrainConfig:
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 20
    seed: int = 42

config = TrainConfig()
```

Log the full configuration, code version, dataset split, and random seed with every experiment.