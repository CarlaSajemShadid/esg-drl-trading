"""
train_marl.py
Phase 3: Train independent DQN agents on all tickers simultaneously (MARL).

WHAT THIS FILE DOES:
  - Loads data for all tickers from merged_dataset.csv
  - Splits: train < VAL_YEAR, val == VAL_YEAR, test >= TEST_YEAR
  - Computes per-ticker sigma (train daily_return std) for ESG penalty scaling
  - Creates one DQN agent per ticker; all act on the same trading day at once
  - Agents experience a competition penalty when multiple invest simultaneously
  - Runs multiple seeds; saves per-seed models and a summary CSV

Usage:
    python src/train_marl.py                              # reads lambda from selected_lambda.json
    python src/train_marl.py --lam 0.1 --beta 0.05       # explicit hyperparams
    python src/train_marl.py --episodes 10 --seeds 42    # quick test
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
from environment     import FEATURE_COLS
from marl_environment import MARLTradingEnv
from dqn_agent       import DQNAgent
from train           import train_val_test_split, resolve_lam, compute_metrics
from config          import SEEDS, DEFAULT_BETA, SELECTED_LAMBDA_FILE


# -----------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------

def run_marl_episode(env, agents, train=True):
    """
    Run one full episode with all agents acting simultaneously.
    Returns total rewards per ticker and the full decision history.
    """
    obs           = env.reset()
    total_rewards = {t: 0.0 for t in env.tickers}

    while True:
        actions = {
            ticker: agents[ticker].select_action(obs[ticker], greedy=(not train))
            for ticker in env.tickers
        }

        next_obs, rewards, done, _ = env.step(actions)

        if train:
            for ticker in env.tickers:
                agents[ticker].push(obs[ticker], actions[ticker],
                                    rewards[ticker], next_obs[ticker], done)
                agents[ticker].learn()

        for ticker in env.tickers:
            total_rewards[ticker] += rewards[ticker]
        obs = next_obs

        if done:
            break

    return total_rewards, env.histories


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam",      type=float, default=None,
                        help="ESG penalty weight (default: read from selected_lambda.json)")
    parser.add_argument("--beta",     type=float, default=DEFAULT_BETA,
                        help="Competition penalty weight")
    parser.add_argument("--episodes", type=int,   default=100, help="Training episodes")
    parser.add_argument("--seeds",    type=int,   nargs="+",   default=None)
    parser.add_argument("--out_dir",  default=None)
    parser.add_argument("--fig_dir",  default=None)
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else SEEDS

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH   = os.path.join(BASE, "data", "merged_dataset.csv")
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures")
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    lam = resolve_lam(args.lam, BASE)

    print("\nLoading data...")
    df_all  = pd.read_csv(DATA_PATH, parse_dates=["date"])
    tickers = sorted(df_all["ticker"].unique().tolist())
    print(f"  Tickers : {tickers}")
    print(f"  lam={lam}  beta={args.beta}  seeds={seeds}  episodes={args.episodes}")

    # Build per-ticker train/test splits, scalers, sigmas
    train_data, test_data, scalers, sigmas = {}, {}, {}, {}
    for ticker in tickers:
        df                   = df_all[df_all["ticker"] == ticker].copy()
        train_df, _, test_df = train_val_test_split(df)
        sigma                = float(train_df["daily_return"].std())
        scaler               = StandardScaler()
        scaler.fit(train_df[FEATURE_COLS].values)
        train_data[ticker]   = train_df
        test_data[ticker]    = test_df
        scalers[ticker]      = scaler
        sigmas[ticker]       = sigma
        print(f"  {ticker}: train={len(train_df)}  test={len(test_df)}  sigma={sigma:.5f}")

    all_seed_metrics = []

    for seed in seeds:
        print(f"\n{'='*55}")
        print(f"Seed {seed}  |  lam={lam}  beta={args.beta}  {args.episodes} episodes")
        print(f"{'='*55}")

        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass

        train_env = MARLTradingEnv(train_data, lam=lam, beta=args.beta,
                                   scalers=scalers, sigmas=sigmas)
        test_env  = MARLTradingEnv(test_data,  lam=lam, beta=args.beta,
                                   scalers=scalers, sigmas=sigmas)

        agents = {
            ticker: DQNAgent(
                state_dim=train_env.state_dim, action_dim=train_env.action_dim,
                lr=1e-3, gamma=0.99,
                eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                batch_size=64, target_update=100,
            )
            for ticker in tickers
        }

        ep_rewards_all = {t: [] for t in tickers}
        for ep in range(1, args.episodes + 1):
            ep_rw, _ = run_marl_episode(train_env, agents, train=True)
            for t in tickers:
                ep_rewards_all[t].append(ep_rw[t])
            if ep % 10 == 0:
                avg = np.mean([ep_rw[t] for t in tickers])
                print(f"  Episode {ep:4d}/{args.episodes}  avg_reward={avg:.4f}  "
                      f"eps={agents[tickers[0]].eps:.3f}")

        # Save per-seed models
        for ticker in tickers:
            mpath = os.path.join(OUT_DIR, f"dqn_marl_{ticker}_seed{seed}.pt")
            agents[ticker].save(mpath)
        print(f"  Models saved (seed {seed})")

        # Save training histories
        for ticker in tickers:
            hcsv = os.path.join(OUT_DIR, f"train_history_marl_{ticker}_seed{seed}.csv")
            pd.DataFrame({"episode": range(1, args.episodes+1),
                          "reward": ep_rewards_all[ticker]}).to_csv(hcsv, index=False)

        # Evaluate
        for ticker in agents:
            agents[ticker].eps = 0.0
        _, eval_histories = run_marl_episode(test_env, agents, train=False)

        # Save per-seed eval CSVs
        all_eval = []
        for ticker, hist in eval_histories.items():
            df_h = pd.DataFrame(hist)
            df_h.to_csv(os.path.join(OUT_DIR, f"marl_eval_{ticker}_seed{seed}.csv"), index=False)
            all_eval.append(df_h)
        combined = pd.concat(all_eval, ignore_index=True)
        combined.to_csv(os.path.join(OUT_DIR, f"multi_eval_seed{seed}.csv"), index=False)

        # Compute metrics per ticker
        seed_row = {"seed": seed}
        print(f"\n  Metrics (seed {seed}):")
        for ticker, hist in eval_histories.items():
            m = compute_metrics(hist, lam)
            invest_rate = m["invest_rate"]
            if invest_rate < 0.01:
                print(f"  WARNING: {ticker} invest_rate={invest_rate:.4f} < 1% "
                      f"(lam={lam}, seed={seed}). May be avoiding all investment.")
            for k, v in m.items():
                seed_row[f"{ticker}_{k}"] = v
            print(f"    {ticker}: total={m['total_reward']:.4f}  "
                  f"invest_rate={invest_rate:.3f}  sharpe={m['sharpe_like']:.4f}")
        all_seed_metrics.append(seed_row)

    # ---- Summary across seeds ----
    # One row per seed. Update the rows for the seeds run now and keep rows
    # for other seeds, so running seeds as separate jobs doesn't erase them.
    summary_csv = os.path.join(OUT_DIR, "marl_summary.csv")
    summary = pd.DataFrame(all_seed_metrics)
    if os.path.exists(summary_csv):
        old = pd.read_csv(summary_csv)
        old = old[~old["seed"].isin(summary["seed"])]
        summary = pd.concat([old, summary], ignore_index=True)
    summary = summary.sort_values("seed").reset_index(drop=True)
    summary.to_csv(summary_csv, index=False)
    print(f"\nSummary saved -> {summary_csv}  (seeds: {summary['seed'].tolist()})")

    # Aggregate training curve (last seed only)
    agg = [sum(ep_rewards_all[t][ep] for t in tickers) for ep in range(args.episodes)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(agg, alpha=0.4, label="Aggregate reward")
    if len(agg) >= 20:
        ax.plot(pd.Series(agg).rolling(20).mean(), color="red", linewidth=2, label="20-ep avg")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "training_curve_MARL.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Figure saved -> {fig_path}")

    # Cumulative reward per ticker (last seed)
    fig, ax = plt.subplots(figsize=(9, 4))
    for ticker, hist in eval_histories.items():
        ax.plot(pd.DataFrame(hist)["reward"].cumsum(), label=ticker)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title("MARL Cumulative Reward -- Eval (last seed)")
    ax.legend()
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "cumulative_reward_MARL_eval.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Figure saved -> {fig_path}\n")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# Phase 3: trains 5+ DQN agents in a multi-agent RL setup.
#
#   1. Splits each ticker by calendar year (train < VAL_YEAR, test >= TEST_YEAR).
#   2. Computes per-ticker sigma to sigma-scale the ESG penalty.
#   3. For each seed: reseeds RNGs, trains all agents, evaluates on test set.
#   4. Saves per-seed models (dqn_marl_{ticker}_seed{n}.pt) and eval CSVs.
#
# Key outputs:
#   outputs/dqn_marl_{TICKER}_seed{N}.pt     -- model weights
#   outputs/marl_eval_{TICKER}_seed{N}.csv   -- per-step eval log
#   outputs/multi_eval_seed{N}.csv           -- combined eval log
#   outputs/marl_summary.csv                 -- one row per seed (updated, not overwritten)
# =============================================================================
