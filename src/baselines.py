"""
baselines.py
Supervised ML baselines + Non-ESG DQN for comparison with RL models.

Models:
  - Logistic Regression
  - Random Forest
  - MLP (sklearn)
  - Non-ESG DQN (lambda=0, isolates the ESG penalty effect)

Label: 1 if next-day return > 0 (buy signal), else 0 (skip signal).
All models are evaluated using the same ESG-aware reward formula so that
results are directly comparable to single-agent and MARL outputs.

Usage:
    python src/baselines.py
    python src/baselines.py --ticker MSFT --lam 0.1
"""

import argparse
import os
import sys
import random
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from environment import ESGTradingEnv, FEATURE_COLS
from dqn_agent import DQNAgent
from train import train_val_test_split, resolve_lam, run_episode, compute_metrics
from config import SEEDS


def build_labels(df):
    """1 if today's return > 0, else 0. Label aligns with the reward signal."""
    df = df.copy()
    df["label"] = (df["daily_return"] > 0).astype(int)
    return df.reset_index(drop=True)


def eval_supervised(model, test_df, scaler, lam, sigma=1.0):
    """Run a supervised classifier on the test set, return ESG-aware reward history."""
    X = scaler.transform(test_df[FEATURE_COLS].values)
    preds = model.predict(X)
    history = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        action = int(preds[i])
        if action == 1:
            fin_return = float(row["daily_return"])
            esg        = float(row["esg_score"])
            reward     = fin_return - lam * (1.0 - esg) * sigma
        else:
            reward = 0.0
        history.append({
            "t":          i,
            "ticker":     row.get("ticker", ""),
            "date":       str(row["date"]),
            "action":     action,
            "reward":     reward,
            "esg_score":  float(row["esg_score"]),
            "fin_return": float(row["daily_return"]),
        })
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker",   default="AAPL")
    parser.add_argument("--lam",      type=float, default=None)
    parser.add_argument("--episodes", type=int,   default=100, help="Episodes for Non-ESG DQN")
    parser.add_argument("--out_dir",  default=None, help="Output directory (default: outputs/)")
    args = parser.parse_args()

    BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE, "data",    "merged_dataset.csv")
    OUT_DIR   = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    os.makedirs(OUT_DIR, exist_ok=True)

    lam = resolve_lam(args.lam, BASE)

    print(f"\nLoading data for {args.ticker}...")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df[df["ticker"] == args.ticker].copy()
    if df.empty:
        raise ValueError(f"Ticker {args.ticker} not found in dataset.")

    df = build_labels(df)
    train_df, _, test_df = train_val_test_split(df)

    sigma  = float(train_df["daily_return"].std())
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLS].values)
    X_train = scaler.transform(train_df[FEATURE_COLS].values)
    y_train = train_df["label"].values
    X_test  = scaler.transform(test_df[FEATURE_COLS].values)
    y_test  = test_df["label"].values
    print(f"  sigma={sigma:.5f}  lam={lam}  train={len(train_df)}  test={len(test_df)}")

    results = {}

    # -- Logistic Regression ---------------------------------------------------
    random.seed(42); np.random.seed(42)
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=500, random_state=42)
    lr_model.fit(X_train, y_train)
    hist = eval_supervised(lr_model, test_df, scaler, lam, sigma)
    results["Logistic Regression"] = compute_metrics(hist, lam)
    results["Logistic Regression"]["accuracy"] = round(accuracy_score(y_test, lr_model.predict(X_test)), 4)
    pd.DataFrame(hist).to_csv(os.path.join(OUT_DIR, f"lr_eval_{args.ticker}.csv"), index=False)

    # -- Random Forest ---------------------------------------------------------
    random.seed(42); np.random.seed(42)
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    hist = eval_supervised(rf_model, test_df, scaler, lam, sigma)
    results["Random Forest"] = compute_metrics(hist, lam)
    results["Random Forest"]["accuracy"] = round(accuracy_score(y_test, rf_model.predict(X_test)), 4)
    pd.DataFrame(hist).to_csv(os.path.join(OUT_DIR, f"rf_eval_{args.ticker}.csv"), index=False)

    # -- MLP -------------------------------------------------------------------
    random.seed(42); np.random.seed(42)
    print("Training MLP...")
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mlp_model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000, random_state=42)
        mlp_model.fit(X_train, y_train)
    for w in caught:
        if "ConvergenceWarning" in str(w.category):
            print(f"  WARNING: MLP ConvergenceWarning — consider raising max_iter further.")
    hist = eval_supervised(mlp_model, test_df, scaler, lam, sigma)
    results["MLP"] = compute_metrics(hist, lam)
    results["MLP"]["accuracy"] = round(accuracy_score(y_test, mlp_model.predict(X_test)), 4)
    pd.DataFrame(hist).to_csv(os.path.join(OUT_DIR, f"mlp_eval_{args.ticker}.csv"), index=False)

    # -- Non-ESG DQN (lambda=0) — averaged over all seeds ---------------------
    print(f"Training Non-ESG DQN (lam=0, {args.episodes} episodes, {len(SEEDS)} seeds)...")
    seed_metrics_nonesg = []
    no_esg_hist_last = None
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed)
        try:
            import torch as _torch; _torch.manual_seed(seed)
        except ImportError:
            pass
        train_env_no_esg = ESGTradingEnv(train_df, lam=0.0, scaler=scaler, sigma=sigma)
        test_env_no_esg  = ESGTradingEnv(test_df,  lam=0.0, scaler=scaler, sigma=sigma)
        agent_no_esg = DQNAgent(
            state_dim=train_env_no_esg.state_dim,
            action_dim=train_env_no_esg.action_dim,
            lr=1e-3, gamma=0.99,
            eps_start=1.0, eps_end=0.05, eps_decay=0.995,
            batch_size=64, target_update=100,
        )
        for _ in range(args.episodes):
            run_episode(train_env_no_esg, agent_no_esg, train=True)
        agent_no_esg.eps = 0.0
        _, no_esg_hist = run_episode(test_env_no_esg, agent_no_esg, train=False)
        seed_metrics_nonesg.append(compute_metrics(no_esg_hist, 0.0))
        no_esg_hist_last = no_esg_hist

    numeric_keys = [k for k in seed_metrics_nonesg[0] if isinstance(seed_metrics_nonesg[0][k], (int, float))]
    nonesg_avg = {k: float(np.mean([m[k] for m in seed_metrics_nonesg if not np.isnan(m[k])])) for k in numeric_keys}
    results["Non-ESG DQN"] = nonesg_avg
    results["Non-ESG DQN"]["accuracy"] = float("nan")
    pd.DataFrame(no_esg_hist_last).to_csv(os.path.join(OUT_DIR, f"nonesg_dqn_eval_{args.ticker}.csv"), index=False)

    # -- Summary ---------------------------------------------------------------
    summary = pd.DataFrame(results).T
    out_path = os.path.join(OUT_DIR, "summary_metrics.csv")
    summary.to_csv(out_path)

    print(f"\n{'-'*65}")
    print(f"Baseline Comparison — {args.ticker} (lam={args.lam})")
    print(f"{'-'*65}")
    print(summary.to_string())
    print(f"{'-'*65}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This file trains and evaluates four baseline models for comparison with the
# ESG-aware DQN. All models are scored using the same ESG-adjusted reward
# formula so results are directly comparable.
#
# Models:
#   Logistic Regression -- simple linear classifier (buy if next return > 0)
#   Random Forest       -- non-linear ensemble classifier
#   MLP                 -- supervised neural network (sklearn)
#   Non-ESG DQN         -- DQN trained with lambda=0 (no ESG penalty),
#                          isolates the effect of ESG-awareness
#
# Key output:
#   outputs/summary_metrics.csv  -- one row per model with all metrics
# =============================================================================