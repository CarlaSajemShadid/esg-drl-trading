"""
compare_rf_dqn.py
Direct comparison: Random Forest vs ESG-aware DQN on the same test set.

Outputs
-------
outputs/comparison_rf_dqn.csv   - side-by-side metrics table
figures/comparison_rf_dqn.png   - cumulative reward curves on one chart

Usage
-----
    python src/compare_rf_dqn.py
    python src/compare_rf_dqn.py --ticker MSFT --lam 0.1
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from environment import ESGTradingEnv, FEATURE_COLS
from dqn_agent import DQNAgent
from train import train_test_split, run_episode, compute_metrics


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def build_labels(df):
    """1 if next-day return > 0 (buy signal), else 0 (skip)."""
    df = df.copy()
    df["label"] = (df["daily_return"].shift(-1) > 0).astype(int)
    return df.dropna(subset=["label"]).reset_index(drop=True)


def eval_rf(model, test_df, scaler, lam):
    """Run the Random Forest on the test set and return an ESG-aware reward history."""
    X = scaler.transform(test_df[FEATURE_COLS].values)
    preds = model.predict(X)
    history = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        action = int(preds[i])
        if action == 1:
            fin_return = float(row["daily_return"])
            esg        = float(row["esg_score"])
            reward     = fin_return - lam * (1.0 - esg)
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker",   default="AAPL")
    parser.add_argument("--lam",      type=float, default=0.1)
    parser.add_argument("--episodes", type=int,   default=100,
                        help="DQN training episodes")
    parser.add_argument("--out_dir",  default=None, help="Output directory (default: outputs/)")
    parser.add_argument("--fig_dir",  default=None, help="Figures directory (default: figures/)")
    args = parser.parse_args()

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH   = os.path.join(BASE, "data",    "merged_dataset.csv")
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures_ieee")
    MODEL_PATH  = os.path.join(OUT_DIR, f"dqn_{args.ticker}.pt")
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print(f"\nLoading data for {args.ticker}...")
    df_all = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df     = df_all[df_all["ticker"] == args.ticker].copy()
    if df.empty:
        raise ValueError(f"Ticker {args.ticker} not found in dataset.")

    # NOTE (June 29 2026 — bug fix):
    # The original script did train_test_split on df_labeled (= df with last row
    # dropped by build_labels), then fit the scaler on that smaller split.
    # The DQN, however, was trained by train.py which splits the FULL df and fits
    # the scaler on THAT training set.  Feeding the DQN states scaled with the
    # wrong statistics caused it to output Q(skip) > Q(invest) for every state,
    # so invest_rate was 0.0 in all results.
    #
    # Fix: split the full df first (matching train.py exactly), fit scaler once on
    # that training set, then build RF labels WITHIN each split separately.
    # This keeps the scaler consistent for both models and avoids any label leakage.
    train_df, test_df = train_test_split(df)
    print(f"  Train: {len(train_df)} rows | Test: {len(test_df)} rows")

    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLS].values)

    # ------------------------------------------------------------------
    # Random Forest
    # ------------------------------------------------------------------
    # Build next-day labels within each split (not on full df) to avoid leakage.
    # build_labels drops the last row of whatever df it receives (shift NaN),
    # so train_labeled and test_labeled each lose one trailing row — acceptable.
    print("\nTraining Random Forest...")
    train_labeled = build_labels(train_df)
    test_labeled  = build_labels(test_df)

    X_train = scaler.transform(train_labeled[FEATURE_COLS].values)
    y_train = train_labeled["label"].values

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    rf_history  = eval_rf(rf, test_labeled, scaler, args.lam)
    rf_metrics  = compute_metrics(rf_history, args.lam)
    rf_metrics["model"] = "Random Forest"
    print(f"  RF total_reward={rf_metrics['total_reward']}  "
          f"invest_rate={rf_metrics['invest_rate']}  "
          f"esg_compliance={rf_metrics['esg_compliance']}")

    # ------------------------------------------------------------------
    # ESG-aware DQN (load pre-trained or train fresh)
    # ------------------------------------------------------------------
    # Reuse same train/test split and scaler — consistent with train.py.
    train_env = ESGTradingEnv(train_df, lam=args.lam, scaler=scaler)
    test_env  = ESGTradingEnv(test_df,  lam=args.lam, scaler=scaler)

    agent = DQNAgent(
        state_dim=train_env.state_dim,
        action_dim=train_env.action_dim,
        lr=1e-3, gamma=0.99,
        eps_start=1.0, eps_end=0.05, eps_decay=0.995,
        batch_size=64, target_update=100,
    )

    print(f"\nTraining DQN for {args.episodes} episodes...")
    for ep in range(1, args.episodes + 1):
        run_episode(train_env, agent, train=True)
        if ep % 10 == 0:
            print(f"  Episode {ep}/{args.episodes}  eps={agent.eps:.3f}")
    agent.save(MODEL_PATH)
    print(f"  Model saved -> {MODEL_PATH}")

    agent.eps = 0.0
    _, dqn_history = run_episode(test_env, agent, train=False)
    dqn_metrics  = compute_metrics(dqn_history, args.lam)
    dqn_metrics["model"] = f"ESG DQN (lam={args.lam})"
    print(f"  DQN total_reward={dqn_metrics['total_reward']}  "
          f"invest_rate={dqn_metrics['invest_rate']}  "
          f"esg_compliance={dqn_metrics['esg_compliance']}")

    # ------------------------------------------------------------------
    # Metrics comparison table
    # ------------------------------------------------------------------
    comparison = pd.DataFrame([rf_metrics, dqn_metrics]).set_index("model")
    out_csv = os.path.join(OUT_DIR, "comparison_rf_dqn.csv")
    comparison.to_csv(out_csv)

    print(f"\n{'='*60}")
    print(f"  RF vs ESG DQN -- {args.ticker}  (lam={args.lam})")
    print(f"{'='*60}")
    print(comparison.to_string())
    print(f"{'='*60}")
    print(f"\nSaved -> {out_csv}")

    # ------------------------------------------------------------------
    # Cumulative reward comparison plot
    # ------------------------------------------------------------------
    rf_cum  = pd.DataFrame(rf_history)["reward"].cumsum().values
    dqn_cum = pd.DataFrame(dqn_history)["reward"].cumsum().values

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.dpi": 300,
    })
    fig, ax = plt.subplots(figsize=(3.5, 2.625))
    ax.plot(rf_cum,  label="Random Forest",        color="forestgreen", linewidth=2)
    ax.plot(dqn_cum, label=f"ESG DQN (lam={args.lam})", color="steelblue",   linewidth=2)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Test Step (Trading Day)")
    ax.set_ylabel("Cumulative ESG-Adjusted Reward")
    ax.set_title(f"Random Forest vs ESG DQN -- {args.ticker}")
    ax.legend()
    plt.tight_layout()

    fig_path = os.path.join(FIGURES_DIR, "comparison_rf_dqn.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved -> {fig_path}")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This file directly compares Random Forest vs the ESG-aware DQN on the same
# test set for a single ticker (default: AAPL).
#
# The Random Forest predicts whether to invest based on next-day return labels.
# The DQN learns through trial and error using the ESG-adjusted reward.
# Both are evaluated using the same ESG reward formula so results are fair.
#
# Key outputs:
#   outputs/comparison_rf_dqn.csv      -- side-by-side metrics table
#   figures/comparison_rf_dqn.png      -- cumulative reward chart (both models)
# =============================================================================