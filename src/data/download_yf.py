import argparse
from pathlib import Path
import yfinance as yf
import pandas as pd

def download_one(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    df = df.reset_index()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    df["Ticker"] = ticker
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", type=str, default="AAPL,TSLA,MSFT,INFY")
    p.add_argument("--start", type=str, default="2015-01-01")
    p.add_argument("--end", type=str, default="2025-01-01")  # covers 2015–2024
    p.add_argument("--out_dir", type=str, default="data/raw")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    for t in tickers:
        df = download_one(t, args.start, args.end)
        out_path = out_dir / f"{t}.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {t}: {len(df)} rows -> {out_path}")

if __name__ == "__main__":
    main()
