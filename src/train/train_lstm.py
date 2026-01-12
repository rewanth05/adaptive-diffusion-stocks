import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import StockWindowDataset, WindowSpec
from src.models.lstm import LSTMForecast

def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_split(processed_dir: Path, ticker: str, split: str) -> pd.DataFrame:
    return pd.read_csv(processed_dir / ticker / f"{split}.csv")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_dir", type=str, default="data/processed")
    p.add_argument("--ticker", type=str, default="AAPL")
    p.add_argument("--L", type=int, default=60)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="outputs/checkpoints")
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processed_dir = Path(args.processed_dir)
    ticker_dir = processed_dir / args.ticker

    with open(ticker_dir / "scaler.json", "r") as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]

    train_df = load_split(processed_dir, args.ticker, "train")
    val_df = load_split(processed_dir, args.ticker, "val")
    test_df = load_split(processed_dir, args.ticker, "test")

    spec = WindowSpec(L=args.L, H=args.H)

    train_ds = StockWindowDataset(train_df, feature_cols=feature_cols, spec=spec)
    thr = train_ds.regime_threshold
    val_ds = StockWindowDataset(val_df, feature_cols=feature_cols, spec=spec, regime_threshold=thr)
    test_ds = StockWindowDataset(test_df, feature_cols=feature_cols, spec=spec, regime_threshold=thr)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False)

    model = LSTMForecast(n_features=len(feature_cols), hidden=args.hidden, layers=args.layers, horizon=args.H).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    def run_epoch(loader, train: bool):
        model.train(train)
        losses = []
        for batch in loader:
            x = batch["x_past"].to(device)
            y = batch["y_future"].to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    best_val = 1e9
    out_dir = Path(args.out_dir) / f"lstm_{args.ticker}_L{args.L}_H{args.H}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        tr = run_epoch(train_loader, train=True)
        va = run_epoch(val_loader, train=False)
        print(f"epoch {ep:03d} | train {tr:.6f} | val {va:.6f}")
        if va < best_val:
            best_val = va
            torch.save(
                {"model": model.state_dict(), "feature_cols": feature_cols, "regime_threshold": thr, "args": vars(args)},
                out_dir / "best.pt",
            )

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    te = run_epoch(test_loader, train=False)
    print(f"[TEST] MSE={te:.6f} | saved -> {out_dir/'best.pt'}")

if __name__ == "__main__":
    main()
