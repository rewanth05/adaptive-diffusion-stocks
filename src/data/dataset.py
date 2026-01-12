from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

@dataclass
class WindowSpec:
    L: int = 60
    H: int = 10

class StockWindowDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "LogReturn",
        spec: WindowSpec = WindowSpec(),
        regime_threshold: Optional[float] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.spec = spec

        self.X = self.df[feature_cols].values.astype(np.float32)
        self.y = self.df[target_col].values.astype(np.float32)

        self.valid_idx = []
        n = len(self.df)
        for t in range(spec.L, n - spec.H):
            self.valid_idx.append(t)

        if regime_threshold is None:
            vols = [float(np.std(self.y[t - spec.L : t])) for t in self.valid_idx]
            self.regime_threshold = float(np.median(vols))
        else:
            self.regime_threshold = float(regime_threshold)

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, i: int):
        t = self.valid_idx[i]
        L, H = self.spec.L, self.spec.H

        x_past = self.X[t - L : t]     # (L, F)
        y_future = self.y[t : t + H]   # (H,)

        vol = float(np.std(self.y[t - L : t]))
        regime = 1.0 if vol > self.regime_threshold else 0.0

        return {
            "x_past": torch.from_numpy(x_past),
            "y_future": torch.from_numpy(y_future),
            "vol": torch.tensor([vol], dtype=torch.float32),
            "regime": torch.tensor([regime], dtype=torch.float32),
        }
