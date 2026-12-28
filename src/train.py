"""
train.py
Phase 1: Train a single DQN agent on one ticker (AAPL by default).

WHAT THIS FILE DOES:
  - Loads the merged dataset built by prepare_data.py
  - Splits: train < VAL_YEAR, val == VAL_YEAR, test >= TEST_YEAR
  - Normalizes features using training-set statistics only
  - Computes sigma (train daily_return std) to scale ESG penalty
  - Trains one DQN agent per seed over the training days
  - Evaluates each seed on the 2024 test set
  - Saves per-seed models (dqn_{ticker}_seed{n}.pt) and a mean/std summary

Usage:
    python src/train.py                             # AAPL, reads lambda from selected_lambda.json
    python src/train.py --ticker MSFT --lam 0.1    # explicit lambda
    python src/train.py --episodes 10 --seeds 42   # quick test
"""

import argparse
import json
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from environment import ESGTradingEnv, FEATURE_COLS
from dqn_agent   import DQNAgent
from config      import SEEDS, VAL_YEAR, TEST_YEAR, SELECTED_LAMBDA_FILE


# -----------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------

def train_val_test_split(df):
    """Split by calendar year: train < VAL_YEAR, val == VAL_YEAR, test >= TEST_YEAR."""
    train = df[df["date"].dt.year <  VAL_YEAR ].copy()
    val   = df[df["date"].dt.year == VAL_YEAR ].copy()
    test  = df[df["date"].dt.year >= TEST_YEAR].copy()
    return train, val, test


def resolve_lam(explicit_lam, base_dir):
    """Return the lambda to use: explicit arg wins, else read selected_lambda.json."""
    if explicit_lam is not None:
        return explicit_lam
    path = os.path.join(base_dir, SELECTED_LAMBDA_FILE)
    if os.path.exists(path):
        with open(path) as f:
            return float(json.load(f)["lambda"])
    raise FileNotFoundError(
        f"selected_lambda.json not found at {path}. "
        "Run ablation_lambda.py (Step 2) before any training step."
    )


def run_episode(env, agent, train=True):
    """
    Run one full episode — walk through every trading day once.
    During training: agent stores experiences and learns after each step.
    During evaluation: agent just picks actions, no learning happens.
    Returns the total reward earned and a log of every decision.
    """
    state        = env.reset()
    total_reward = 0.0

    while True:
        action                      = agent.select_action(state, greedy=(not train))
        next_state, reward, done, _ = env.step(action)

        if train:
            agent.push(state, action, reward, next_state, done)
            agent.learn()

        total_reward += reward
        state         = next_state

        if done:
            break

    return total_reward, env.history


def plot_training_curve(rewards, ticker, out_dir, seed=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(rewards, alpha=0.4, label="Episode reward")

    if len(rewards) >= 20:
        roll = pd.Series(rewards).rolling(20).mean()
        ax.plot(roll, color="red", linewidth=2, label="20-ep average")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    plt.tight_layout()
    fname = f"training_curve_{ticker}_seed{seed}.png" if seed is not None else f"training_curve_{ticker}.png"
    path  = os.path.join(out_dir, fname)
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  Saved: {path}")


def plot_cumulative_reward(history, ticker, out_dir, label="eval"):
    df                      = pd.DataFrame(history)
    df["cumulative_reward"] = df["reward"].cumsum()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(df["cumulative_reward"], color="steelblue")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title(f"Cumulative Reward ({label}) -- {ticker}")
    plt.tight_layout()
    path = os.path.join(out_dir, f"cumulative_reward_{ticker}_{label}.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  Saved: {path}")


def compute_metrics(history, lam, rf_daily=0.0):
    df       = pd.DataFrame(history)
    invested = df[df["action"] == 1]

    total_reward   = df["reward"].sum()
    avg_reward     = df["reward"].mean()
    invest_rate    = len(invested) / max(len(df), 1)
    avg_esg        = invested["esg_score"].mean()            if len(invested)  else float("nan")
    esg_compliance = (invested["esg_score"] >= 0.60).mean() if len(invested)  else float("nan")
    avg_return     = invested["fin_return"].mean()           if len(invested)  else float("nan")
    # Sharpe over ALL days: skip days contribute 0 return so they penalise
    # strategies that sit out too often, not just those that invest badly.
    all_returns = df["fin_return"].where(df["action"] == 1, 0.0)
    sharpe_like = float(all_returns.mean() / (all_returns.std() + 1e-9))

    # Portfolio return metrics — calculated exactly from per-day returns saved
    # in the eval CSV; skip days count as 0 return (not excluded).
    cum_return  = float((1.0 + all_returns).prod() - 1.0)
    n_days      = len(all_returns)
    ann_return  = float((1.0 + cum_return) ** (252.0 / max(n_days, 1)) - 1.0)
    cum_product = (1.0 + all_returns).cumprod()
    rolling_max = cum_product.cummax()
    max_drawdown = float(((cum_product - rolling_max) / rolling_max).min())

    # Metrics as defined in Dr. Fu's research guidelines (Sec. 7.3). The legacy
    # metrics above are kept unchanged so saved results still reproduce exactly
    # (sharpe_like also drives lambda selection); these are reported alongside.
    #   sharpe_ann : sqrt(252) * mean(r - rf) / sd(r - rf), sample SD, all days
    #                (cash days count as 0 return); N/A when the SD is 0.
    #   mdd        : max drawdown as a POSITIVE loss, with starting wealth
    #                V0 = 1 included in the running maximum (the legacy
    #                max_drawdown starts the maximum at day 1's value, so a
    #                loss on the first day is missed).
    #   turnover   : number of position changes, starting from cash.
    excess = all_returns - rf_daily
    sd_excess = excess.std(ddof=1)
    sharpe_ann = (float(np.sqrt(252.0) * excess.mean() / sd_excess)
                  if len(excess) > 1 and sd_excess > 0 else float("nan"))
    wealth = np.concatenate([[1.0], cum_product.to_numpy()])
    peak = np.maximum.accumulate(wealth)
    mdd = float(((peak - wealth) / peak).max())
    actions = df["action"].to_numpy()
    turnover = int(np.abs(np.diff(np.concatenate([[0], actions]))).sum())

    return {
        "total_reward":      round(total_reward,    4),
        "avg_reward":        round(avg_reward,       6),
        "invest_rate":       round(invest_rate,      4),
        "avg_esg_invested":  round(avg_esg,          4),
        "esg_compliance":    round(esg_compliance,   4),
        "avg_return":        round(avg_return,        6),
        "sharpe_like":       round(sharpe_like,       4),
        "cumulative_return": round(cum_return,        4),
        "ann_return":        round(ann_return,        4),
        "max_drawdown":      round(max_drawdown,      4),
        "sharpe_ann":        round(sharpe_ann,        4),
        "mdd":               round(mdd,               4),
        "turnover":          turnover,
    }


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker",   default="AAPL",  help="Stock ticker to train on")
    parser.add_argument("--lam",      type=float, default=None,
                        help="ESG penalty weight (default: read from selected_lambda.json)")
    parser.add_argument("--episodes", type=int,   default=100, help="Training episodes")
    parser.add_argument("--seeds",    type=int,   nargs="+",   default=None,
                        help="Random seeds (default: config.SEEDS)")
    parser.add_argument("--out_dir",  default=None, help="Output directory (default: outputs/)")
    parser.add_argument("--fig_dir",  default=None, help="Figures directory (default: figures/)")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else SEEDS

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH   = os.path.join(BASE, "data", "merged_dataset.csv")
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures")
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    lam = resolve_lam(args.lam, BASE)

    print(f"\nLoading data for {args.ticker}...")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df[df["ticker"] == args.ticker].copy()
    if df.empty:
        raise ValueError(f"Ticker {args.ticker} not found in dataset.")
    print(f"  {len(df)} rows loaded.")

    train_df, val_df, test_df = train_val_test_split(df)
    print(f"  Train: {len(train_df)} rows | Val: {len(val_df)} rows | Test: {len(test_df)} rows")

    sigma  = float(train_df["daily_return"].std())
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLS].values)
    print(f"  sigma={sigma:.5f}  lam={lam}")

    # ---- invest-rate check (warning only here; ablation_lambda.py enforces stopping) ----
    # (checked after eval below)

    all_metrics = []

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"Seed {seed}  |  {args.ticker}  |  lam={lam}  |  {args.episodes} episodes")
        print(f"{'='*50}")

        random.seed(seed)
        np.random.seed(seed)

        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass

        train_env = ESGTradingEnv(train_df, lam=lam, scaler=scaler, sigma=sigma)
        test_env  = ESGTradingEnv(test_df,  lam=lam, scaler=scaler, sigma=sigma)

        agent = DQNAgent(
            state_dim=train_env.state_dim,
            action_dim=train_env.action_dim,
            lr=1e-3,
            gamma=0.99,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay=0.995,
            batch_size=64,
            target_update=100,
        )

        rewards = []
        for ep in range(1, args.episodes + 1):
            ep_reward, _ = run_episode(train_env, agent, train=True)
            rewards.append(ep_reward)
            if ep % 10 == 0:
                avg = np.mean(rewards[-10:])
                print(f"  Episode {ep:4d}/{args.episodes}  "
                      f"reward={ep_reward:.4f}  "
                      f"10-ep avg={avg:.4f}  "
                      f"eps={agent.eps:.3f}")

        model_path = os.path.join(OUT_DIR, f"dqn_{args.ticker}_seed{seed}.pt")
        agent.save(model_path)
        print(f"  Model saved -> {model_path}")

        hist_csv = os.path.join(OUT_DIR, f"train_history_{args.ticker}_seed{seed}.csv")
        pd.DataFrame({"episode": range(1, len(rewards)+1), "reward": rewards}).to_csv(hist_csv, index=False)

        plot_training_curve(rewards, args.ticker, FIGURES_DIR, seed=seed)

        print(f"  Evaluating on test set (seed {seed})...")
        agent.eps = 0.0
        _, eval_history = run_episode(test_env, agent, train=False)

        eval_csv = os.path.join(OUT_DIR, f"single_eval_{args.ticker}_seed{seed}.csv")
        pd.DataFrame(eval_history).to_csv(eval_csv, index=False)
        print(f"  Eval saved -> {eval_csv}")

        metrics = compute_metrics(eval_history, lam)
        metrics["seed"] = seed

        invest_rate = metrics["invest_rate"]
        if invest_rate < 0.01:
            print(f"  WARNING: invest_rate={invest_rate:.4f} < 1% for {args.ticker} seed {seed} "
                  f"(lam={lam}). Agent may not be learning to invest.")

        print(f"\n  Metrics (seed {seed}):")
        for k, v in metrics.items():
            print(f"    {k:<22} {v}")

        all_metrics.append(metrics)

    # ---- Summary across seeds ----
    summary_csv = os.path.join(OUT_DIR, f"single_summary_{args.ticker}.csv")
    summary_df  = pd.DataFrame(all_metrics)
    summary_df.to_csv(summary_csv, index=False)

    numeric_cols = [c for c in summary_df.columns if c != "seed"]
    print(f"\n{'-'*50}")
    print(f"Summary across seeds -- {args.ticker}  (lam={lam})")
    print(f"{'-'*50}")
    for col in numeric_cols:
        vals = summary_df[col].dropna()
        print(f"  {col:<22}  mean={vals.mean():.6f}  std={vals.std():.6f}")
    print(f"{'-'*50}")
    print(f"Summary saved -> {summary_csv}\n")

    # Plot cumulative reward for last seed only (representative)
    plot_cumulative_reward(eval_history, args.ticker, FIGURES_DIR, label="eval")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# Phase 1: trains and evaluates a single DQN agent on one stock ticker.
#
#   1. Loads merged_dataset.csv and filters to one ticker.
#   2. Splits by calendar year: train < VAL_YEAR, val == VAL_YEAR, test >= TEST_YEAR.
#   3. Computes sigma (train std of daily_return) to sigma-scale the ESG penalty.
#   4. Normalises features using training-set statistics only.
#   5. For each seed: reseeds RNGs, trains a fresh DQN, evaluates on test set.
#   6. Saves per-seed model, eval CSV, training curve, and a summary CSV.
#
# Key outputs:
#   outputs/dqn_{TICKER}_seed{N}.pt          -- saved model weights per seed
#   outputs/single_eval_{TICKER}_seed{N}.csv -- per-step evaluation log per seed
#   outputs/single_summary_{TICKER}.csv      -- mean/std across seeds
#   figures/training_curve_{TICKER}_seed{N}.png
#   figures/cumulative_reward_{TICKER}_eval.png
# =============================================================================
