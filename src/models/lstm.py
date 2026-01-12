import torch.nn as nn

class LSTMForecast(nn.Module):
    def __init__(self, n_features: int, hidden: int = 128, layers: int = 2, horizon: int = 10, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x_past):
        out, _ = self.lstm(x_past)
        last = out[:, -1, :]
        return self.head(last)
