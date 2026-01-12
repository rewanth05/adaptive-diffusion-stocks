import argparse
from pathlib import Path
import json
import pandas as pd

from src.data.indicators import add_indicators

FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "LogReturn", "Vol_10", "Vol_20",
    "SMA_10", "SMA_20", "EMA_10", "EMA_20",
    "RSI_14", "MACD", "MACD_Signal", "MACD_Hist",
]

def train_val_test_split(df: pd.DataFrame, train_end="2021-12-31", val_end="2022-12-31"):
    df = df.sort_values("Date").reset_index(drop=True)
    train = df[df["Date"] <= train_end].copy()
    val = df[(df["Date"] > train_end) & (df["Date"] <= val_end)].copy()
    test = df[df["Date"] > val_end].copy()
    return train, val, test

def standardize(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cols):
    mu = train[cols].mean()
    sd = train[cols].std().replace(0, 1.0)

    def _z(frame: pd.DataFrame) -> pd.DataFrame:
        return (frame[cols] - mu) / sd

    return _z(train), _z(val), _z(test), mu.to_dict(), sd.to_dict()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", type=str, default="data/raw")
    p.add_argument("--out_dir", type=str, default="data/processed")
    p.add_argument("--train_end", type=str, default="2021-12-31")
    p.add_argument("--val_end", type=str, default="2022-12-31")
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in raw_dir.glob("*.csv"):
        ticker = csv_path.stem
        df = pd.read_csv(csv_path)
        df["Date"] = pd.to_datetime(df["Date"])

        # normalize adj close column naming
        if "Adj_Close" not in df.columns and "Adj Close" in df.columns:
            df = df.rename(columns={"Adj Close": "Adj_Close"})
        if "Adj_Close" not in df.columns and "AdjClose" in df.columns:
            df = df.rename(columns={"AdjClose": "Adj_Close"})

        df = add_indicators(df)

        keep = ["Date", "Ticker"] + [c for c in FEATURE_COLS if c in df.columns]
        df = df[keep].copy().dropna().reset_index(drop=True)

        train, val, test = train_val_test_split(df, args.train_end, args.val_end)

        X_train, X_val, X_test, mu, sd = standardize(train, val, test, FEATURE_COLS)

        def pack(meta_df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
            out = meta_df[["Date", "Ticker"]].copy()
            for c in FEATURE_COLS:
                out[c] = X[c].values
            return out

        (out_dir / ticker).mkdir(parents=True, exist_ok=True)
        pack(train, X_train).to_csv(out_dir / ticker / "train.csv", index=False)
        pack(val, X_val).to_csv(out_dir / ticker / "val.csv", index=False)
        pack(test, X_test).to_csv(out_dir / ticker / "test.csv", index=False)

        with open(out_dir / ticker / "scaler.json", "w") as f:
            json.dump({"mu": mu, "sd": sd, "feature_cols": FEATURE_COLS}, f, indent=2, default=str)

        print(f"[{ticker}] saved to {out_dir/ticker}")

if __name__ == "__main__":
    main()
