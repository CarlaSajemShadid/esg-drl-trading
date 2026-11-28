"""
check_leak.py
=============
Verifies that the look-ahead leak fix is correctly applied before any
training run.

Two checks
----------
1. Row-level lag check
   For each ticker, pick 5 random dates from the training window and
   5 random dates from the test window.  For each sampled date t, assert:

       lag1_col[t]  ==  raw_col[t-1]

   across all five market features (daily_return, volatility,
   volume_zscore, momentum_5, momentum_20).

2. Feature-name guard
   Inspect environment.py and marl_environment.py to confirm that every
   feature column passed to the model contains "_lag1" or is "esg_score".
   Any unlagged feature name (e.g. "daily_return" without "_lag1") is a
   hard failure.

Exit codes
----------
  0  all checks passed
  1  at least one check failed (details printed above the exit line)
"""

import ast
import os
import random
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (relative to esg_project/)
# ---------------------------------------------------------------------------
BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(BASE, "data", "merged_dataset.csv")
SRC      = os.path.dirname(os.path.abspath(__file__))

RANDOM_SEED  = 0
SAMPLE_TRAIN = 5
SAMPLE_TEST  = 5

RAW_FEATURES  = ["daily_return", "volatility", "volume_zscore", "momentum_5", "momentum_20"]
LAG_FEATURES  = [f + "_lag1" for f in RAW_FEATURES]

ALLOWED_FEATURES = set(LAG_FEATURES) | {"esg_score"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def train_test_split(df, test_frac=0.2):
    dates    = sorted(df["date"].unique())
    cut      = int(len(dates) * (1 - test_frac))
    cut_date = dates[cut]
    train    = df[df["date"] <  cut_date]
    test     = df[df["date"] >= cut_date]
    return train, test, cut_date


def check_rows_for_ticker(full_ticker_df, sample_dates, label, failures):
    """
    For each date d in sample_dates, verify that
    lag1_col[d] == raw_col[prev_row] for all five market features.
    """
    df = full_ticker_df.sort_values("date").reset_index(drop=True)
    ticker = df["ticker"].iloc[0]

    for d in sample_dates:
        idx = df.index[df["date"] == d]
        if len(idx) == 0:
            failures.append(f"  [{label}] {ticker} date {d} not found in full ticker df")
            continue
        i = idx[0]
        if i == 0:
            # No previous row — skip (would be NaN anyway after lag)
            continue
        row_t   = df.iloc[i]
        row_tm1 = df.iloc[i - 1]

        for raw, lag in zip(RAW_FEATURES, LAG_FEATURES):
            v_lag = row_t[lag]
            v_raw = row_tm1[raw]
            if np.isnan(v_lag) and np.isnan(v_raw):
                continue          # both NaN is consistent
            if not np.isclose(v_lag, v_raw, rtol=1e-6, atol=1e-9):
                failures.append(
                    f"  [{label}] {ticker}  date={d}  col={lag}  "
                    f"lag1_val={v_lag:.8f}  raw_prev={v_raw:.8f}  MISMATCH"
                )


def extract_feature_cols_from_file(py_path):
    """
    Parse a Python source file and return all string literals that appear
    inside any list named FEATURE_COLS.  Uses AST so it is not fooled by
    comments or strings in docstrings.
    """
    with open(py_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=py_path)

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "FEATURE_COLS":
                    if isinstance(node.value, ast.List):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                found.append(elt.value)
    return found


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng      = random.Random(RANDOM_SEED)
    failures = []

    # -----------------------------------------------------------------------
    # Check 1 — load data
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("CHECK 1 — Row-level lag verification")
    print("=" * 60)

    if not os.path.exists(DATA_CSV):
        print(f"FATAL: dataset not found at {DATA_CSV}")
        sys.exit(1)

    df = pd.read_csv(DATA_CSV, parse_dates=["date"])

    tickers = sorted(df["ticker"].unique())
    print(f"Tickers : {tickers}")
    print(f"Rows    : {len(df)}")

    for ticker in tickers:
        tdf        = df[df["ticker"] == ticker].copy()
        train, test, cut_date = train_test_split(tdf)

        train_dates = list(train["date"].unique())
        test_dates  = list(test["date"].unique())

        # sample from the interior of each split (skip the first row which
        # has no previous-row to check against)
        interior_train = [d for d in train_dates if d != min(train_dates)]
        interior_test  = [d for d in test_dates  if d != min(test_dates)]

        s_train = rng.sample(interior_train, min(SAMPLE_TRAIN, len(interior_train)))
        s_test  = rng.sample(interior_test,  min(SAMPLE_TEST,  len(interior_test)))

        print(f"\n  {ticker}  (train<{cut_date.date()}, test>={cut_date.date()})")
        print(f"    Train sample : {[str(d.date()) for d in sorted(s_train)]}")
        print(f"    Test  sample : {[str(d.date()) for d in sorted(s_test)]}")

        # Pass the FULL ticker dataframe so we always have row t-1
        check_rows_for_ticker(tdf, s_train, "TRAIN", failures)
        check_rows_for_ticker(tdf, s_test,  "TEST",  failures)

    # -----------------------------------------------------------------------
    # Check 2 — FEATURE_COLS guard
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CHECK 2 — FEATURE_COLS contain only lag1 / esg_score")
    print("=" * 60)

    env_files = {
        "environment.py":      os.path.join(SRC, "environment.py"),
        "marl_environment.py": os.path.join(SRC, "marl_environment.py"),
    }

    for fname, fpath in env_files.items():
        if not os.path.exists(fpath):
            print(f"  WARNING: {fname} not found, skipping")
            continue
        cols = extract_feature_cols_from_file(fpath)
        bad  = [c for c in cols if c not in ALLOWED_FEATURES]
        print(f"\n  {fname}")
        print(f"    FEATURE_COLS = {cols}")
        if bad:
            failures.append(
                f"  {fname} contains unlagged feature(s): {bad}"
            )
            print(f"    FAIL — unlagged columns: {bad}")
        else:
            print(f"    OK — all {len(cols)} features are lagged or esg_score")

    # -----------------------------------------------------------------------
    # Result
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    if failures:
        print("LEAK CHECK  ***FAILED***")
        print("=" * 60)
        for msg in failures:
            print(msg)
        sys.exit(1)
    else:
        print("LEAK CHECK  PASSED  — no look-ahead detected")
        print("=" * 60)
        sys.exit(0)


def check_invest_rates(eval_csv_glob_pattern, stop_on_fail=False, min_rate=0.01):
    """
    Read eval CSVs matching a glob pattern and check invest_rate >= min_rate.
    If stop_on_fail=True, sys.exit(1) on first failure (use after single-agent step).
    If stop_on_fail=False, only print warnings (use for MARL, oil compare, etc.).
    """
    import glob
    files = sorted(glob.glob(eval_csv_glob_pattern))
    if not files:
        print(f"  invest_rate check: no files matching {eval_csv_glob_pattern}")
        return

    any_fail = False
    for fpath in files:
        df      = pd.read_csv(fpath)
        invested = df[df["action"] == 1] if "action" in df.columns else pd.DataFrame()
        rate     = len(invested) / max(len(df), 1)
        name     = os.path.basename(fpath)
        if rate < min_rate:
            msg = f"  invest_rate={rate:.4f} < {min_rate:.0%}  [{name}]"
            if stop_on_fail:
                print(f"FAIL: {msg}")
                any_fail = True
            else:
                print(f"WARNING: {msg}")
        else:
            print(f"  OK invest_rate={rate:.4f}  [{name}]")

    if any_fail and stop_on_fail:
        print("Pipeline stopped: invest_rate check failed on single-agent outputs.")
        sys.exit(1)


if __name__ == "__main__":
    main()
