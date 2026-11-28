


"""
prepare_data.py - builds merged_dataset.csv
Falls back to synthetic GBM data if yfinance is unavailable.
"""

import argparse, os, sys
import numpy as np
import pandas as pd

TICKERS    = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "CVX", "COP", "MPC", "VLO"]
START_DATE = "2020-01-01"
END_DATE   = "2024-12-31"
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
ESG_PATH   = os.path.join(DATA_DIR, "esg_scores.csv")
OUT_PATH   = os.path.join(DATA_DIR, "merged_dataset.csv")

FEATURE_COLS = ["daily_return_lag1","volatility_lag1","volume_zscore_lag1","momentum_5_lag1","momentum_20_lag1","esg_score"]

TICKER_PARAMS = {
    "AAPL": {"mu": 0.25, "sigma": 0.28},
    "MSFT": {"mu": 0.30, "sigma": 0.25},
    "NVDA": {"mu": 0.50, "sigma": 0.55},
    "JPM":  {"mu": 0.18, "sigma": 0.30},
    "XOM":  {"mu": 0.12, "sigma": 0.32},
    "CVX":  {"mu": 0.13, "sigma": 0.30},
    "COP":  {"mu": 0.15, "sigma": 0.33},
    "MPC":  {"mu": 0.14, "sigma": 0.35},
    "VLO":  {"mu": 0.13, "sigma": 0.34},
}

def try_download_real():
    try:
        # yfinance connects to Yahoo Finance over the internet and downloads
        # real historical stock data (closing price + volume) for all 5 tickers.
        # This is where the real market data enters the project.

        import yfinance as yf
        raw = yf.download(TICKERS, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
        close  = raw["Close"].stack(future_stack=True).rename("close")
        volume = raw["Volume"].stack(future_stack=True).rename("volume")
        df = pd.concat([close, volume], axis=1).reset_index()
        df.columns = ["date","ticker","close","volume"]
        if df.empty:
            return None
        df["date"] = pd.to_datetime(df["date"])
        # Fall back to synthetic if any ticker is missing
        missing = set(TICKERS) - set(df["ticker"].unique())
        if missing:
            print(f"  Missing tickers {missing}. Falling back to synthetic data.")
            return None
        print(f"  Downloaded {len(df)} real rows.")
        return df
    except Exception as e:
        print(f"  yfinance unavailable ({e}). Using synthetic data.")
        return None

def generate_synthetic():
    # Backup plan: if Yahoo Finance is unavailable, this generates realistic
    # fake stock data using a mathematical model (Geometric Brownian Motion).
    # The AI can still train on this if the internet download fails.
    np.random.seed(42)
    biz_days = pd.bdate_range(START_DATE, END_DATE)
    dt = 1/252
    rows = []
    for ticker, p in TICKER_PARAMS.items():
        mu, sigma = p["mu"], p["sigma"]
        S = 100.0
        for d in biz_days:
            ret = (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*np.random.randn()
            S  *= np.exp(ret)
            rows.append({"date":d,"ticker":ticker,"close":S,"volume":np.random.lognormal(16,0.4)})
    df = pd.DataFrame(rows)
    print(f"  Generated {len(df)} synthetic rows.")
    return df

def build_features(df):
    out = []
    for ticker, grp in df.groupby("ticker"):
        grp = grp.copy().sort_values("date")
        grp["daily_return"]  = grp["close"].pct_change()
        grp["volatility"]    = grp["daily_return"].rolling(20).std()
        vm = grp["volume"].rolling(20).mean()
        vs = grp["volume"].rolling(20).std()
        grp["volume_zscore"] = (grp["volume"] - vm) / (vs + 1e-9)
        grp["momentum_5"]    = grp["close"].pct_change(5)
        grp["momentum_20"]   = grp["close"].pct_change(20)
        # Shift all market features by 1 day so the agent observes yesterday's
        # values when deciding today's action — eliminates look-ahead bias.
        grp["daily_return_lag1"]  = grp["daily_return"].shift(1)
        grp["volatility_lag1"]    = grp["volatility"].shift(1)
        grp["volume_zscore_lag1"] = grp["volume_zscore"].shift(1)
        grp["momentum_5_lag1"]    = grp["momentum_5"].shift(1)
        grp["momentum_20_lag1"]   = grp["momentum_20"].shift(1)
        out.append(grp)
    return pd.concat(out, ignore_index=True)

def merge_esg(df, esg_path):
    # ESG scores are imported from the local file data/esg_scores.csv.
    # This file was included in your project and contains one ESG score
    # per company per year. It gets merged onto every trading day.
    esg = pd.read_csv(esg_path, parse_dates=["date"])
    # Normalize datetime precision so merge_asof keys match
    df["date"]  = df["date"].astype("datetime64[us]")
    esg["date"] = esg["date"].astype("datetime64[us]")
    out = []
    for ticker, grp in df.groupby("ticker"):
        grp   = grp.copy().sort_values("date")
        esg_t = esg[esg["ticker"]==ticker].sort_values("date")
        merged = pd.merge_asof(grp, esg_t[["date","esg_score"]], on="date", direction="backward")
        out.append(merged)
    result = pd.concat(out, ignore_index=True)
    result["esg_score"] = result.groupby("ticker")["esg_score"].ffill().bfill()
    return result

def clean_and_save(df, out_path):
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}  ({len(df)} rows)")
    return df

if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    prices = try_download_real()
    if prices is None:
        prices = generate_synthetic()
    prices = build_features(prices)
    prices = merge_esg(prices, ESG_PATH)
    df     = clean_and_save(prices, OUT_PATH)
    print("\nSample:")
    print(df[["date","ticker"]+FEATURE_COLS].head(6).to_string(index=False))

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This file builds merged_dataset.csv — the single data file used by every
# other script in the project.
#
# Steps it runs:
#   1. Downloads real daily stock prices from Yahoo Finance (yfinance).
#      Falls back to synthetic GBM data if the internet is unavailable.
#   2. Calculates six financial features per ticker per day:
#      daily_return, volatility, volume_zscore, momentum_5, momentum_20.
#   3. Merges annual ESG scores from data/esg_scores.csv onto each trading day
#      using a backward fill so every row always has an ESG value.
#   4. Drops rows with missing values and saves the result.
#
# Tickers : AAPL, MSFT, NVDA, JPM, XOM, CVX, COP, MPC, VLO
# Output  : data/merged_dataset.csv
# =============================================================================
