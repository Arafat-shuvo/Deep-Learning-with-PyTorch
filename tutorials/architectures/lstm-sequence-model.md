# LSTM Sequence Model

LSTMs model sequential dependencies using gated recurrent state.

```python
import torch.nn as nn
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)
    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1])
```

Input shape is `(batch, time, features)`. Normalize using training data and compare with simple forecasting baselines.