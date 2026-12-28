


"""
prepare_data.py - builds merged_dataset.csv from real Yahoo Finance data.
Stops with an error if the real data cannot be downloaded in full.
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

class RealDataError(RuntimeError):
    """Raised when real market data cannot be loaded in full."""

def download_real():
    # yfinance connects to Yahoo Finance over the internet and downloads
    # real historical stock data (closing price + volume) for all 9 tickers.
    # There is no fallback: if anything is missing, stop with a clear error
    # so that no experiment can ever run on incomplete or fake data.
    try:
        import yfinance as yf
    except ImportError as e:
        raise RealDataError(
            "yfinance is not installed. Run: pip install -r requirements.txt"
        ) from e

    try:
        raw = yf.download(TICKERS, start=START_DATE, end=END_DATE,
                          auto_adjust=True, progress=False)
    except Exception as e:
        raise RealDataError(
            f"Downloading prices from Yahoo Finance failed ({e}). "
            "Check your internet connection and try again."
        ) from e

    if raw is None or raw.empty:
        raise RealDataError("Yahoo Finance returned no data. Try again later.")

    close  = raw["Close"].stack(future_stack=True).rename("close")
    volume = raw["Volume"].stack(future_stack=True).rename("volume")
    df = pd.concat([close, volume], axis=1).reset_index()
    df.columns = ["date","ticker","close","volume"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"])

    missing = sorted(set(TICKERS) - set(df["ticker"].unique()))
    if missing:
        raise RealDataError(f"No price data downloaded for: {', '.join(missing)}")

    # Catch partial downloads: every ticker must cover the whole period.
    span = df.groupby("ticker")["date"].agg(["min", "max"])
    late  = span[span["min"] > pd.Timestamp(START_DATE) + pd.Timedelta(days=10)]
    early = span[span["max"] < pd.Timestamp(END_DATE)   - pd.Timedelta(days=10)]
    if not late.empty or not early.empty:
        bad = sorted(set(late.index) | set(early.index))
        raise RealDataError(
            f"Incomplete price history for: {', '.join(bad)}\n{span.loc[bad]}"
        )

    print(f"  Downloaded {len(df)} real rows.")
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

def merge_esg(df, esg_path, legacy_backfill=False):
    # ESG scores are imported from the local file data/esg_scores.csv.
    # This file was included in your project and contains one ESG score
    # per company per year. It gets merged onto every trading day.
    #
    # Each trading day gets the most recent score dated ON OR BEFORE that
    # day (merge_asof, direction="backward"), so no day ever sees a score
    # from the future. A score is treated as available from its row date
    # (Dec 31 of the rating year); real ratings are published later, so
    # this is optimistic, and a publication-date lag is still to be added.
    #
    # Days before a ticker's first score have no ESG value and are dropped
    # by clean_and_save. With the current file (first scores dated
    # 2020-12-31) that removes Feb-Dec 2020.
    #
    # legacy_backfill=True restores the old behaviour, which back-filled the
    # FIRST score onto the earlier days (all of 2020 used the 2020-12-31
    # score, a look-ahead). Use it only to reproduce the v1.0 results.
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
    result["esg_score"] = result.groupby("ticker")["esg_score"].ffill()
    n_missing = int(result["esg_score"].isna().sum())
    if legacy_backfill:
        result["esg_score"] = result.groupby("ticker")["esg_score"].bfill()
        print(f"  LEGACY: back-filled future ESG scores onto {n_missing} rows "
              "(look-ahead; for reproducing v1.0 only).")
    elif n_missing:
        print(f"  {n_missing} rows fall before their ticker's first ESG score; "
              "they have no ESG value and will be dropped.")
    return result

def clean_and_save(df, out_path):
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}  ({len(df)} rows)")
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy-esg-backfill", action="store_true",
                    help="back-fill each ticker's first ESG score onto earlier "
                         "days, as v1.0 did (look-ahead; only for reproducing "
                         "the v1.0 results)")
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        prices = download_real()
    except RealDataError as e:
        sys.exit(f"ERROR: could not load real market data.\n{e}\n"
                 f"{OUT_PATH} was NOT changed.")
    prices = build_features(prices)
    prices = merge_esg(prices, ESG_PATH, legacy_backfill=args.legacy_esg_backfill)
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
#      Stops with an error if the download fails or is incomplete
#      (there is no synthetic-data fallback).
#   2. Calculates six financial features per ticker per day:
#      daily_return, volatility, volume_zscore, momentum_5, momentum_20.
#   3. Merges annual ESG scores from data/esg_scores.csv onto each trading day
#      using a backward fill so every row always has an ESG value.
#   4. Drops rows with missing values and saves the result.
#
# Tickers : AAPL, MSFT, NVDA, JPM, XOM, CVX, COP, MPC, VLO
# Output  : data/merged_dataset.csv
# =============================================================================
