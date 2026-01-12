import numpy as np
import pandas as pd

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))

def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    price = df["Adj_Close"] if "Adj_Close" in df.columns else df["Close"]

    df["LogPrice"] = np.log(price.replace(0, np.nan))
    df["LogReturn"] = df["LogPrice"].diff()

    df["SMA_10"] = price.rolling(10).mean()
    df["SMA_20"] = price.rolling(20).mean()
    df["EMA_10"] = ema(price, 10)
    df["EMA_20"] = ema(price, 20)

    df["Vol_10"] = df["LogReturn"].rolling(10).std()
    df["Vol_20"] = df["LogReturn"].rolling(20).std()

    df["RSI_14"] = rsi(price, 14)
    m_line, s_line, hist = macd(price)
    df["MACD"] = m_line
    df["MACD_Signal"] = s_line
    df["MACD_Hist"] = hist

    return df
