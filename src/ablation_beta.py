"""
ablation_beta.py
Phase 3 experiment: vary the competition penalty weight beta in the MARL
environment to show how penalising crowded trades changes agent behaviour.

Beta controls how much agents are penalised when multiple of them choose to
invest on the same day (simulating that crowded trades hurt real returns).
Beta=0 means no competition penalty — agents act independently.
Higher beta forces agents to spread out their investments.

Beta values tested : 0     (no competition penalty)
                     0.01  (light competition awareness)
                     0.05  (default)
                     0.10  (strong competition penalty)

Outputs
-------
outputs/ablation_beta.csv           - per-beta metrics averaged across tickers
figures/ablation_beta_reward.png    - aggregate cumulative reward per beta
figures/ablation_beta_bar.png       - invest-rate and avg competition per beta

Usage
-----
    python src/ablation_beta.py
    python src/ablation_beta.py --episodes 150
"""

import argparse
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from environment      import FEATURE_COLS
from marl_environment import MARLTradingEnv
from dqn_agent        import DQNAgent
from train            import train_val_test_split, resolve_lam
from train_marl       import run_marl_episode, compute_metrics
from config           import BETAS, SEEDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int,  default=100, help="Training episodes per beta")
    parser.add_argument("--seeds",    type=int,  nargs="+",   default=None,
                        help="Seeds to average over (default: config.SEEDS)")
    parser.add_argument("--out_dir",  default=None, help="Output directory (default: outputs/)")
    parser.add_argument("--fig_dir",  default=None, help="Figures directory (default: figures/)")
    args = parser.parse_args()

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH   = os.path.join(BASE, "data",    "merged_dataset.csv")
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures")
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    seeds = args.seeds if args.seeds is not None else SEEDS
    lam   = resolve_lam(None, BASE)

    print("\nLoading data...")
    df_all  = pd.read_csv(DATA_PATH, parse_dates=["date"])
    tickers = sorted(df_all["ticker"].unique().tolist())
    print(f"  Tickers: {tickers}  lam={lam}")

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

    rows        = []    # collects one summary dict per beta value
    cum_agg     = {}    # aggregate cumulative reward curves for the plot

    for beta in BETAS:
        print(f"\n  Training MARL with beta={beta} ({args.episodes} episodes, {len(seeds)} seeds)...")

        seed_ticker_metrics = []  # [{ticker: metrics_dict}, ...] one per seed
        seed_step_rewards   = []  # [np.array of aggregate step rewards] one per seed
        seed_avg_comp       = []  # avg invest_count per seed
        last_eval_histories = {}  # saved from final seed for invest-rate check

        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            try:
                import torch as _torch
                _torch.manual_seed(seed)
            except ImportError:
                pass

            train_env = MARLTradingEnv(train_data, lam=lam, beta=beta,
                                       scalers=scalers, sigmas=sigmas)
            test_env  = MARLTradingEnv(test_data,  lam=lam, beta=beta,
                                       scalers=scalers, sigmas=sigmas)

            agents = {
                t: DQNAgent(
                    state_dim=train_env.state_dim, action_dim=train_env.action_dim,
                    lr=1e-3, gamma=0.99,
                    eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                    batch_size=64, target_update=100,
                )
                for t in tickers
            }

            for _ in range(args.episodes):
                run_marl_episode(train_env, agents, train=True)

            for t in agents:
                agents[t].eps = 0.0

            _, eval_histories = run_marl_episode(test_env, agents, train=False)

            ticker_metrics   = {t: compute_metrics(h, lam) for t, h in eval_histories.items()}
            last_eval_histories = eval_histories
            seed_ticker_metrics.append(ticker_metrics)

            step_rewards = np.zeros(len(next(iter(eval_histories.values()))))
            for hist in eval_histories.values():
                step_rewards += pd.DataFrame(hist)["reward"].values
            seed_step_rewards.append(step_rewards)

            all_hist_df = pd.concat([pd.DataFrame(h) for h in eval_histories.values()])
            avg_comp_seed = all_hist_df[all_hist_df["action"] == 1]["invest_count"].mean() \
                            if "invest_count" in all_hist_df.columns else float("nan")
            seed_avg_comp.append(avg_comp_seed)

            avg_invest_seed = np.nanmean([m["invest_rate"] for m in ticker_metrics.values()])
            print(f"    seed={seed}  avg_invest_rate={avg_invest_seed:.3f}  avg_invest_count={avg_comp_seed:.2f}")

        # --- average across seeds ---
        def _mean_metric(key):
            return float(np.nanmean(
                [np.nanmean([s[t][key] for t in tickers]) for s in seed_ticker_metrics]
            ))

        avg_invest = _mean_metric("invest_rate")
        avg_reward = _mean_metric("total_reward")
        avg_esg    = _mean_metric("avg_esg_invested")
        avg_sharpe = _mean_metric("sharpe_like")
        avg_comp   = float(np.nanmean(seed_avg_comp))

        # save per-ticker detail (averaged across seeds) for this beta
        ticker_rows = []
        for t in tickers:
            m_avg = {k: float(np.nanmean([s[t][k] for s in seed_ticker_metrics]))
                     for k in seed_ticker_metrics[0][t]}
            ticker_rows.append({
                "ticker":           t,
                "invested_days":    round(m_avg.get("invest_rate", float("nan")) * len(test_data[t]), 1),
                "sharpe_like":      round(m_avg["sharpe_like"],      4),
                "avg_esg_invested": round(m_avg["avg_esg_invested"],  4),
                "total_reward":     round(m_avg["total_reward"],      4),
            })
        per_ticker_df   = pd.DataFrame(ticker_rows).set_index("ticker")
        per_ticker_path = os.path.join(OUT_DIR, f"ablation_beta_{beta:.2f}_tickers.csv")
        per_ticker_df.to_csv(per_ticker_path)
        print(f"    Saved per-ticker -> {per_ticker_path}")

        # Save last seed's per-step eval so check_invest_rates can read them
        for t, hist in last_eval_histories.items():
            pd.DataFrame(hist).to_csv(
                os.path.join(OUT_DIR, f"beta_eval_{t}_b{beta:.2f}.csv"), index=False
            )

        rows.append({
            "beta":             beta,
            "avg_invest_rate":  round(avg_invest, 4),
            "avg_total_reward": round(avg_reward, 4),
            "avg_esg_invested": round(avg_esg,    4),
            "avg_sharpe_like":  round(avg_sharpe,  4),
            "avg_invest_count": round(avg_comp,    3),
        })

        cum_agg[f"beta={beta}"] = np.mean(seed_step_rewards, axis=0).cumsum()

        print(f"    avg_total_reward={avg_reward:.4f}  avg_invest_rate={avg_invest:.3f}  avg_invest_count={avg_comp:.2f}")

    # save metrics table
    results  = pd.DataFrame(rows).set_index("beta")
    csv_path = os.path.join(OUT_DIR, "ablation_beta.csv")
    results.to_csv(csv_path)
    print(f"\nSaved -> {csv_path}")

    # ------------------------------------------------------------------
    # Figure 1: aggregate cumulative reward per beta value
    # beta=0 may earn more short-term but agents crowd the same days;
    # higher beta forces diversification which may stabilise the curve.
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.dpi": 300,
    })
    fig, ax = plt.subplots(figsize=(3.5, 2.625))
    colors = ["gray", "steelblue", "darkorange", "crimson"]
    for (label, curve), color in zip(cum_agg.items(), colors):
        ax.plot(curve, label=label, color=color, linewidth=1.8)
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax.set_xlabel("Test Step (Trading Day)")
    ax.set_ylabel("Aggregate Cumulative Reward (all agents)")
    ax.set_title("Effect of Crowding Penalty (beta) on MARL Cumulative Reward")
    ax.legend(title="Beta")
    plt.tight_layout()
    p1 = os.path.join(FIGURES_DIR, "ablation_beta_reward.png")
    plt.savefig(p1, dpi=300)
    plt.close()
    print(f"Saved -> {p1}")

    # ------------------------------------------------------------------
    # Figure 2: bar charts — invest-rate and avg crowding vs beta
    # As beta rises agents should invest on fewer days (to avoid penalties)
    # and the average number of simultaneous investors should drop.
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    beta_labels = [str(b) for b in BETAS]

    axes[0].bar(beta_labels, results["avg_invest_rate"], color="steelblue", edgecolor="black")
    axes[0].set_xlabel("Beta (crowding penalty weight)")
    axes[0].set_ylabel("Avg Investment Rate")
    axes[0].set_title("Investment Rate vs Beta")
    axes[0].set_ylim(0, 1)

    axes[1].bar(beta_labels, results["avg_invest_count"], color="salmon", edgecolor="black")
    axes[1].set_xlabel("Beta (crowding penalty weight)")
    axes[1].set_ylabel("Avg Simultaneous Investors per Day")
    axes[1].set_title("Market Crowding vs Beta")

    fig.suptitle(f"Beta Ablation -- MARL (lam={lam})", fontsize=9, fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(FIGURES_DIR, "ablation_beta_bar.png")
    plt.savefig(p2, dpi=300)
    plt.close()
    print(f"Saved -> {p2}")

    print(f"\n{'='*55}")
    print("  Beta Ablation Summary")
    print(f"{'='*55}")
    print(results.to_string())
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This script answers: "Does penalising crowded trades change how the MARL
# agents coordinate, and does it improve overall performance?"
#
# Five DQN agents are trained together for each of four beta values. Beta=0
# means agents ignore competition and may all pile into the same stocks on the
# same day. Higher beta discourages this, forcing agents to diversify.
#
# Key outputs:
#   ablation_beta.csv           -- metrics table (one row per beta)
#   ablation_beta_reward.png    -- aggregate cumulative reward per beta
#   ablation_beta_bar.png       -- invest-rate and crowding bars vs beta
# =============================================================================
