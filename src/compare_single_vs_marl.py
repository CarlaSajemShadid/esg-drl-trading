"""
compare_single_vs_marl.py
Phase 3 experiment: compare single-agent DQN vs MARL DQN across all seeds.

For each seed and each ticker, loads the pre-trained models and evaluates
both on the test set. Reports mean ± std across seeds.

Outputs
-------
outputs/single_vs_marl_metrics.csv    - per-ticker, per-seed, per-model metrics
figures/single_vs_marl_bar.png        - grouped bar chart of key metrics

Usage
-----
    python src/compare_single_vs_marl.py
    python src/compare_single_vs_marl.py --lam 0.1
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from environment      import ESGTradingEnv, FEATURE_COLS
from marl_environment import MARLTradingEnv
from dqn_agent        import DQNAgent
from train            import train_val_test_split, resolve_lam, run_episode, compute_metrics
from train_marl       import run_marl_episode
from config           import SEEDS, DEFAULT_BETA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam",      type=float, default=None)
    parser.add_argument("--beta",     type=float, default=DEFAULT_BETA)
    parser.add_argument("--seeds",    type=int,   nargs="+", default=None)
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

    print(f"\nCompare single-agent vs MARL  |  lam={lam}  beta={args.beta}  seeds={seeds}")

    df_all  = pd.read_csv(DATA_PATH, parse_dates=["date"])
    tickers = sorted(df_all["ticker"].unique().tolist())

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

    all_rows = []

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"Seed {seed}")
        print(f"{'='*50}")

        # ---- Single-agent eval ----
        for ticker in tickers:
            model_path = os.path.join(OUT_DIR, f"dqn_{ticker}_seed{seed}.pt")
            if not os.path.exists(model_path):
                print(f"  WARNING: {model_path} not found, skipping {ticker} seed {seed}")
                continue

            test_env = ESGTradingEnv(test_data[ticker], lam=lam,
                                     scaler=scalers[ticker], sigma=sigmas[ticker])
            agent = DQNAgent(
                state_dim=test_env.state_dim, action_dim=test_env.action_dim,
                lr=1e-3, gamma=0.99,
                eps_start=0.0, eps_end=0.0, eps_decay=1.0,
                batch_size=64, target_update=100,
            )
            agent.load(model_path)
            agent.eps = 0.0

            _, history = run_episode(test_env, agent, train=False)
            m = compute_metrics(history, lam)
            m.update({"ticker": ticker, "seed": seed, "model": "Single-Agent DQN"})
            all_rows.append(m)

            invest_rate = m["invest_rate"]
            if invest_rate < 0.01:
                print(f"  WARNING: {ticker} single-agent invest_rate={invest_rate:.4f} < 1%")
            print(f"  {ticker} single: reward={m['total_reward']:.4f}  "
                  f"invest_rate={invest_rate:.3f}  sharpe={m['sharpe_like']:.4f}")

        # ---- MARL eval ----
        marl_paths = {t: os.path.join(OUT_DIR, f"dqn_marl_{t}_seed{seed}.pt") for t in tickers}
        missing    = [t for t, p in marl_paths.items() if not os.path.exists(p)]
        if missing:
            print(f"  WARNING: missing MARL models for seed {seed}: {missing}. Skipping MARL.")
            continue

        test_env_marl = MARLTradingEnv(test_data, lam=lam, beta=args.beta,
                                        scalers=scalers, sigmas=sigmas)
        agents = {}
        for ticker in tickers:
            a = DQNAgent(
                state_dim=test_env_marl.state_dim, action_dim=test_env_marl.action_dim,
                lr=1e-3, gamma=0.99,
                eps_start=0.0, eps_end=0.0, eps_decay=1.0,
                batch_size=64, target_update=100,
            )
            a.load(marl_paths[ticker])
            a.eps  = 0.0
            agents[ticker] = a

        _, eval_histories = run_marl_episode(test_env_marl, agents, train=False)

        for ticker, hist in eval_histories.items():
            m = compute_metrics(hist, lam)
            m.update({"ticker": ticker, "seed": seed, "model": "MARL DQN"})
            all_rows.append(m)

            invest_rate = m["invest_rate"]
            if invest_rate < 0.01:
                print(f"  WARNING: {ticker} MARL invest_rate={invest_rate:.4f} < 1%")
            print(f"  {ticker} MARL  : reward={m['total_reward']:.4f}  "
                  f"invest_rate={invest_rate:.3f}  sharpe={m['sharpe_like']:.4f}")

    if not all_rows:
        print("No results collected — are model files missing?")
        return

    results  = pd.DataFrame(all_rows)
    csv_path = os.path.join(OUT_DIR, "single_vs_marl_metrics.csv")
    results.to_csv(csv_path, index=False)
    print(f"\nFull results saved -> {csv_path}")

    # ---- Mean ± std across seeds ----
    metric_cols = ["total_reward", "invest_rate", "esg_compliance", "sharpe_like"]
    summary = (results.groupby(["ticker", "model"])[metric_cols]
               .agg(["mean", "std"])
               .round(4))
    print(f"\n{'='*60}")
    print("  Mean ± std across seeds")
    print(f"{'='*60}")
    print(summary.to_string())

    overall = (results.groupby("model")[metric_cols]
               .agg(["mean", "std"])
               .round(4))
    print(f"\n{'='*60}")
    print("  Overall average across all tickers and seeds")
    print(f"{'='*60}")
    print(overall.to_string())

    # ---- Bar chart: mean total_reward and invest_rate per ticker ----
    mean_df = results.groupby(["ticker", "model"])[metric_cols].mean().reset_index()
    tickers_plot = sorted(mean_df["ticker"].unique())
    x     = np.arange(len(tickers_plot))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for idx, (metric, ylabel) in enumerate([("total_reward", "Total Reward"),
                                             ("invest_rate",  "Investment Rate")]):
        ax = axes[idx]
        single_vals = mean_df[mean_df["model"] == "Single-Agent DQN"].set_index("ticker").reindex(tickers_plot)[metric]
        marl_vals   = mean_df[mean_df["model"] == "MARL DQN"].set_index("ticker").reindex(tickers_plot)[metric]
        ax.bar(x - width/2, single_vals, width, label="Single-Agent DQN",
               color="steelblue", edgecolor="black")
        ax.bar(x + width/2, marl_vals,   width, label="MARL DQN",
               color="darkorange", edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(tickers_plot)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}: Single vs MARL (mean over seeds)")
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
        ax.legend()

    plt.suptitle("Single-Agent DQN vs MARL DQN", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "single_vs_marl_bar.png")
    plt.savefig(p, dpi=300)
    plt.close()
    print(f"\nFigure saved -> {p}\n")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# Loads pre-trained single-agent and MARL models for every seed, evaluates
# both on the test set, and reports mean ± std across seeds.
#
# Key outputs:
#   outputs/single_vs_marl_metrics.csv  -- full metrics table
#   figures/single_vs_marl_bar.png      -- grouped bar chart
# =============================================================================
