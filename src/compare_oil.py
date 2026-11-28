"""
compare_oil.py
Compares ESG-aware DQN vs Random Forest across the five oil companies
(XOM, CVX, COP, MPC, VLO) and contrasts them with the tech group
(AAPL, MSFT, NVDA) to show how ESG penalties change investment behaviour
in low-ESG vs high-ESG sectors.

Outputs
-------
outputs/oil_comparison_metrics.csv   - per-ticker and per-sector metrics
figures/oil_cumulative_reward.png    - cumulative reward for all oil tickers
figures/sector_invest_rate.png       - invest-rate bar chart: oil vs tech
figures/sector_esg_vs_invest.png     - ESG score vs invest-rate scatter

Usage
-----
    python src/compare_oil.py
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from environment import ESGTradingEnv, FEATURE_COLS
from dqn_agent import DQNAgent
from train import train_val_test_split, resolve_lam, run_episode, compute_metrics
from config import SEEDS

OIL_TICKERS  = ["XOM", "CVX", "COP", "MPC", "VLO"]
TECH_TICKERS = ["AAPL", "MSFT", "NVDA"]
ALL_TICKERS  = OIL_TICKERS + TECH_TICKERS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_labels(df):
    """1 if today's return > 0, else 0. Label aligns with the reward signal."""
    df = df.copy()
    df["label"] = (df["daily_return"] > 0).astype(int)
    return df.reset_index(drop=True)


def eval_rf(model, test_df, scaler, lam, sigma=1.0):
    X = scaler.transform(test_df[FEATURE_COLS].values)
    preds = model.predict(X)
    history = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        action = int(preds[i])
        if action == 1:
            reward = float(row["daily_return"]) - lam * (1.0 - float(row["esg_score"])) * sigma
        else:
            reward = 0.0
        history.append({
            "t": i, "ticker": row.get("ticker", ""),
            "date": str(row["date"]), "action": action,
            "reward": reward, "esg_score": float(row["esg_score"]),
            "fin_return": float(row["daily_return"]),
        })
    return history


def run_ticker(ticker, df_all, out_dir, lam):
    """Load saved DQN + train RF for one ticker. Returns (rf_metrics, dqn_metrics, rf_history, dqn_history, avg_esg)."""
    df = df_all[df_all["ticker"] == ticker].copy()

    df_labeled = build_labels(df)
    train_lbl, _, test_lbl = train_val_test_split(df_labeled)

    sigma  = float(train_lbl["daily_return"].std())
    scaler = StandardScaler()
    scaler.fit(train_lbl[FEATURE_COLS].values)

    avg_esg = float(test_lbl["esg_score"].mean())

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(scaler.transform(train_lbl[FEATURE_COLS].values), train_lbl["label"].values)
    rf_hist    = eval_rf(rf, test_lbl, scaler, lam, sigma)
    rf_metrics = compute_metrics(rf_hist, lam)
    pd.DataFrame(rf_hist).to_csv(os.path.join(out_dir, f"rf_eval_{ticker}.csv"), index=False)

    # --- ESG DQN: average metrics across all seeds; load saved models from train.py ---
    train_env = ESGTradingEnv(train_lbl, lam=lam, scaler=scaler, sigma=sigma)
    test_env  = ESGTradingEnv(test_lbl,  lam=lam, scaler=scaler, sigma=sigma)

    seed_dqn_metrics = []
    seed_dqn_rewards = []
    dqn_hist_rep     = None
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed)
        try:
            import torch as _t; _t.manual_seed(seed)
        except ImportError:
            pass
        agent = DQNAgent(
            state_dim=train_env.state_dim, action_dim=train_env.action_dim,
            lr=1e-3, gamma=0.99,
            eps_start=1.0, eps_end=0.05, eps_decay=0.995,
            batch_size=64, target_update=100,
        )
        model_path = os.path.join(out_dir, f"dqn_{ticker}_seed{seed}.pt")
        if os.path.exists(model_path):
            agent.load(model_path)
            print(f"  [{ticker}] Loaded -> {model_path}")
        else:
            print(f"  [{ticker}] Training DQN seed={seed} (100 episodes)...")
            for _ in range(100):
                run_episode(train_env, agent, train=True)
            agent.save(model_path)
            print(f"  [{ticker}] Saved -> {model_path}")

        agent.eps = 0.0
        _, dqn_hist = run_episode(test_env, agent, train=False)
        seed_dqn_metrics.append(compute_metrics(dqn_hist, lam))
        seed_dqn_rewards.append([s["reward"] for s in dqn_hist])
        dqn_hist_rep = dqn_hist

    numeric_keys = [k for k in seed_dqn_metrics[0] if isinstance(seed_dqn_metrics[0][k], (int, float))]
    dqn_metrics = {k: float(np.mean([m[k] for m in seed_dqn_metrics if not np.isnan(m[k])])) for k in numeric_keys}

    invest_rate = dqn_metrics["invest_rate"]
    if invest_rate < 0.05:
        print(f"  WARNING: {ticker} DQN invest_rate={invest_rate:.4f} < 5%")

    # Build representative history using mean reward across seeds for plots
    mean_rewards = np.mean(seed_dqn_rewards, axis=0)
    dqn_hist = [dict(s) for s in dqn_hist_rep]
    for i, step in enumerate(dqn_hist):
        step["reward"] = float(mean_rewards[i])

    return rf_metrics, dqn_metrics, rf_hist, dqn_hist, avg_esg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=None, help="Output directory (default: outputs/)")
    parser.add_argument("--fig_dir", default=None, help="Figures directory (default: figures/)")
    args = parser.parse_args()

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH   = os.path.join(BASE, "data",    "merged_dataset.csv")
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures")
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    lam = resolve_lam(None, BASE)

    print("Loading dataset...")
    df_all = pd.read_csv(DATA_PATH, parse_dates=["date"])

    rows = []
    oil_rf_hists  = {}
    oil_dqn_hists = {}
    all_rf_hists  = {}
    all_dqn_hists = {}

    for ticker in ALL_TICKERS:
        print(f"\n--- {ticker} ---")
        rf_m, dqn_m, rf_h, dqn_h, avg_esg = run_ticker(ticker, df_all, OUT_DIR, lam)

        sector = "Oil" if ticker in OIL_TICKERS else "Tech"
        rows.append({"ticker": ticker, "sector": sector, "avg_esg": round(avg_esg, 3),
                     "model": "Random Forest", **rf_m})
        rows.append({"ticker": ticker, "sector": sector, "avg_esg": round(avg_esg, 3),
                     "model": "ESG DQN",       **dqn_m})

        if ticker in OIL_TICKERS:
            oil_rf_hists[ticker]  = rf_h
            oil_dqn_hists[ticker] = dqn_h
        all_rf_hists[ticker]  = rf_h
        all_dqn_hists[ticker] = dqn_h

        print(f"  RF  invest_rate={rf_m['invest_rate']:.3f}  total_reward={rf_m['total_reward']:.4f}")
        print(f"  DQN invest_rate={dqn_m['invest_rate']:.3f}  total_reward={dqn_m['total_reward']:.4f}")

    results = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "oil_comparison_metrics.csv")
    results.to_csv(csv_path, index=False)
    print(f"\nSaved metrics -> {csv_path}")

    # save step-by-step reward histories for all tickers and both models
    hist_rows = []
    for ticker in ALL_TICKERS:
        for row in all_rf_hists[ticker]:
            hist_rows.append({**row, "model": "Random Forest"})
        for row in all_dqn_hists[ticker]:
            hist_rows.append({**row, "model": "ESG DQN"})
    hist_df   = pd.DataFrame(hist_rows)
    hist_path = os.path.join(OUT_DIR, "oil_histories.csv")
    hist_df.to_csv(hist_path, index=False)
    print(f"Saved histories -> {hist_path}")

    # ------------------------------------------------------------------
    # Figure 1: Cumulative reward for oil tickers (DQN vs RF per subplot)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.dpi": 300,
    })
    fig, axes = plt.subplots(len(OIL_TICKERS), 1, figsize=(3.5, 2.0 * len(OIL_TICKERS)), sharex=False)
    for ax, ticker in zip(axes, OIL_TICKERS):
        rf_cum  = pd.DataFrame(oil_rf_hists[ticker])["reward"].cumsum().values
        dqn_cum = pd.DataFrame(oil_dqn_hists[ticker])["reward"].cumsum().values
        ax.plot(rf_cum,  label="Random Forest", color="forestgreen", linewidth=1.8)
        ax.plot(dqn_cum, label="ESG DQN",        color="steelblue",   linewidth=1.8)
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
        ax.set_title(ticker)
        ax.set_ylabel("Cum. Reward")
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Test Step (Trading Day)")
    fig.suptitle("Oil Companies: Random Forest vs ESG DQN", fontsize=9, fontweight="bold")
    plt.tight_layout()
    p1 = os.path.join(FIGURES_DIR, "oil_cumulative_reward.png")
    plt.savefig(p1, dpi=300)
    plt.close()
    print(f"Saved -> {p1}")

    # ------------------------------------------------------------------
    # Figure 2: Invest-rate bar chart — oil vs tech, RF vs DQN
    # ------------------------------------------------------------------
    pivot = results.pivot_table(index=["sector","ticker"], columns="model", values="invest_rate")
    oil_pivot  = pivot.loc["Oil"]
    tech_pivot = pivot.loc["Tech"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=False)
    for ax, piv, title, color_rf, color_dqn in [
        (axes[0], oil_pivot,  "Oil Sector",  "lightcoral",  "salmon"),
        (axes[1], tech_pivot, "Tech Sector", "lightgreen",  "mediumseagreen"),
    ]:
        x     = np.arange(len(piv))
        width = 0.35
        ax.bar(x - width/2, piv["Random Forest"], width, label="Random Forest", color=color_rf,  edgecolor="black")
        ax.bar(x + width/2, piv["ESG DQN"],        width, label="ESG DQN",       color=color_dqn, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(piv.index, rotation=15)
        ax.set_ylabel("Investment Rate")
        ax.set_title(title)
        ax.legend()
        ax.set_ylim(0, 1)
    fig.suptitle(f"Investment Rate: RF vs ESG DQN (lam={lam})", fontsize=9, fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(FIGURES_DIR, "sector_invest_rate.png")
    plt.savefig(p2, dpi=300)
    plt.close()
    print(f"Saved -> {p2}")

    # ------------------------------------------------------------------
    # Figure 3: ESG score vs invest-rate scatter
    # ------------------------------------------------------------------
    dqn_rows = results[results["model"] == "ESG DQN"]
    rf_rows  = results[results["model"] == "Random Forest"]

    fig, ax = plt.subplots(figsize=(3.5, 2.625))
    for df_s, label, marker, color in [
        (dqn_rows, "ESG DQN",        "o", "steelblue"),
        (rf_rows,  "Random Forest",  "s", "forestgreen"),
    ]:
        ax.scatter(df_s["avg_esg"], df_s["invest_rate"],
                   label=label, marker=marker, color=color, s=80, edgecolors="black")
        for _, r in df_s.iterrows():
            ax.annotate(r["ticker"], (r["avg_esg"], r["invest_rate"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=8)

    ax.set_xlabel("Average ESG Score (test period)")
    ax.set_ylabel("Investment Rate")
    ax.set_title("ESG Score vs Investment Rate by Ticker")
    ax.legend()
    plt.tight_layout()
    p3 = os.path.join(FIGURES_DIR, "sector_esg_vs_invest.png")
    plt.savefig(p3, dpi=300)
    plt.close()
    print(f"Saved -> {p3}")

    # ------------------------------------------------------------------
    # Print sector summary
    # ------------------------------------------------------------------
    sector_summary = results.groupby(["sector", "model"])[["invest_rate", "total_reward", "esg_compliance"]].mean()
    print(f"\n{'='*60}")
    print("  Sector Summary")
    print(f"{'='*60}")
    print(sector_summary.to_string())
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
