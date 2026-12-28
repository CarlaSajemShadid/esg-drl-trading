"""
ablation_lambda.py
Sweep lambda across all tickers on the 2023 validation set,
select ONE global lambda, and save it to selected_lambda.json.

Selection rule:
  Among lambdas where >= 50% of tickers have invest_rate >= 5%,
  pick the lambda with the highest mean validation Sharpe-like ratio
  (computed over all days; skip days contribute 0 return).
  (Total-reward always favors lambda=0, so we use Sharpe instead.)

Outputs
-------
outputs/ablation_lambda.csv          - full val table (ticker x lambda)
outputs/selected_lambda.json         - {"lambda": <chosen>}
figures/ablation_lambda_reward.png   - cumulative val-reward curves per lambda
figures/ablation_lambda_bar.png      - invest-rate and avg-ESG bar charts

Usage
-----
    python src/ablation_lambda.py
    python src/ablation_lambda.py --episodes 50   # faster sweep
"""

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one core per run

import argparse
import json
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from environment import ESGTradingEnv, FEATURE_COLS
from dqn_agent   import DQNAgent
from train       import train_val_test_split, run_episode, compute_metrics
from config      import RETURN_COL, load_dataset, LAMBDAS, VAL_YEAR, TEST_YEAR, SELECTED_LAMBDA_FILE, SEEDS


def train_and_validate(train_df, val_df, scaler, sigma, lam, seed, episodes):
    """One (ticker, lambda, seed) run; returns its 2023 validation metrics."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    train_env = ESGTradingEnv(train_df, lam=lam, scaler=scaler, sigma=sigma)
    val_env   = ESGTradingEnv(val_df,   lam=lam, scaler=scaler, sigma=sigma)

    agent = DQNAgent(
        state_dim=train_env.state_dim, action_dim=train_env.action_dim,
        lr=1e-3, gamma=0.99,
        eps_start=1.0, eps_end=0.05, eps_decay=0.995,
        batch_size=64, target_update=100,
    )

    for _ in range(episodes):
        run_episode(train_env, agent, train=True)

    agent.eps = 0.0
    _, val_history = run_episode(val_env, agent, train=False)
    return compute_metrics(val_history, lam)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int,   default=50, help="Training episodes per (ticker, lambda)")
    parser.add_argument("--seeds",    type=int,   nargs="+",  default=None,
                        help="Seeds to average over (default: config.SEEDS)")
    parser.add_argument("--jobs",     type=int,
                        default=max(1, min(12, os.cpu_count() - 4)), help="Runs to do in parallel")
    parser.add_argument("--out_dir",  default=None)
    parser.add_argument("--fig_dir",  default=None)
    args = parser.parse_args()

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures")
    LAM_JSON    = os.path.join(BASE, SELECTED_LAMBDA_FILE)
    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    seeds = args.seeds if args.seeds is not None else SEEDS

    print("\nLoading dataset...")
    df_all  = load_dataset()
    tickers = sorted(df_all["ticker"].unique().tolist())
    print(f"  Tickers: {tickers}  seeds={seeds}")

    # rows[ticker][lam] = metrics dict
    all_rows = {ticker: {} for ticker in tickers}

    # Runs are independent (each reseeds itself), so do them in parallel.
    from concurrent.futures import ProcessPoolExecutor
    pool, jobs = ProcessPoolExecutor(args.jobs), {}
    for ticker in tickers:
        train_df, val_df, _ = train_val_test_split(df_all[df_all["ticker"] == ticker].copy())
        if train_df.empty or val_df.empty:
            continue
        scaler = StandardScaler().fit(train_df[FEATURE_COLS].values)
        for lam in LAMBDAS:
            for seed in seeds:
                jobs[ticker, lam, seed] = pool.submit(
                    train_and_validate, train_df, val_df, scaler,
                    float(train_df[RETURN_COL].std()), lam, seed, args.episodes)

    for ticker in tickers:
        print(f"\n{'='*55}")
        print(f"  {ticker}")
        print(f"{'='*55}")

        df       = df_all[df_all["ticker"] == ticker].copy()
        train_df, val_df, _ = train_val_test_split(df)

        if train_df.empty or val_df.empty:
            print(f"  WARNING: {ticker} has empty train or val split, skipping.")
            continue

        sigma  = float(train_df[RETURN_COL].std())
        scaler = StandardScaler()
        scaler.fit(train_df[FEATURE_COLS].values)
        print(f"  sigma={sigma:.5f}  train={len(train_df)}  val={len(val_df)}")

        for lam in LAMBDAS:
            seed_metrics = []
            for seed in seeds:
                seed_metrics.append(jobs[ticker, lam, seed].result())

            numeric_keys = [k for k in seed_metrics[0] if isinstance(seed_metrics[0][k], (int, float))]
            m = {k: float(np.mean([sm[k] for sm in seed_metrics if not np.isnan(sm[k])])) for k in numeric_keys}
            m["ticker"] = ticker
            m["lam"]    = lam
            m["sigma"]  = round(sigma, 6)
            all_rows[ticker][lam] = m

            print(f"  lam={lam:<5}  invest_rate={m['invest_rate']:.3f}  "
                  f"sharpe={m['sharpe_like']:.4f}  total_reward={m['total_reward']:.4f}"
                  f"  (mean over {len(seeds)} seeds)")

    # -----------------------------------------------------------------------
    # Build full val table
    # -----------------------------------------------------------------------
    flat_rows = [m for ticker in tickers for m in all_rows[ticker].values()]
    val_table = pd.DataFrame(flat_rows)
    csv_path  = os.path.join(OUT_DIR, "ablation_lambda.csv")
    val_table.to_csv(csv_path, index=False)
    print(f"\nFull val table saved -> {csv_path}")

    # -----------------------------------------------------------------------
    # Global lambda selection
    # Criterion: best mean val Sharpe among lambdas where >= 50% of
    # tickers have invest_rate >= invest_threshold (5%).
    # -----------------------------------------------------------------------
    # The printed text and plot labels below are built from these two values,
    # so they always state the rule that is actually applied.
    invest_threshold = 0.05
    min_ticker_frac  = 0.5

    print(f"\n{'='*55}")
    print(f"  Lambda Selection (val Sharpe, invest_rate >= {invest_threshold:.0%} rule)")
    print(f"{'='*55}")

    lam_stats = []
    for lam in LAMBDAS:
        rows_for_lam = [all_rows[t][lam] for t in tickers if lam in all_rows[t]]
        if not rows_for_lam:
            continue
        invest_rates = [r["invest_rate"] for r in rows_for_lam]
        sharpes      = [r["sharpe_like"] for r in rows_for_lam
                        if not np.isnan(r["sharpe_like"])]
        frac_ok      = sum(1 for ir in invest_rates if ir >= invest_threshold) / len(invest_rates)
        mean_sharpe  = float(np.mean(sharpes)) if sharpes else float("-inf")

        lam_stats.append({
            "lam": lam, "frac_investing": round(frac_ok, 3),
            "mean_val_sharpe": round(mean_sharpe, 4),
            "eligible": frac_ok >= min_ticker_frac,
        })
        flag = "ELIGIBLE" if frac_ok >= min_ticker_frac else "skip"
        print(f"  lam={lam:<5}  frac_investing={frac_ok:.2f}  mean_sharpe={mean_sharpe:.4f}  {flag}")

    eligible = [s for s in lam_stats if s["eligible"]]
    if not eligible:
        print("\nWARNING: No lambda met the invest_rate criterion — falling back to lam=0.1")
        chosen_lam = 0.1
    else:
        chosen_lam = max(eligible, key=lambda s: s["mean_val_sharpe"])["lam"]

    print(f"\n  >>> Selected lambda = {chosen_lam} <<<")

    with open(LAM_JSON, "w") as f:
        json.dump({"lambda": chosen_lam}, f, indent=2)
    print(f"  Saved -> {LAM_JSON}")

    # -----------------------------------------------------------------------
    # Print pivot tables for all key metrics
    # -----------------------------------------------------------------------
    for metric in ["invest_rate", "sharpe_like", "total_reward", "avg_esg_invested"]:
        try:
            pivot = val_table.pivot_table(index="ticker", columns="lam", values=metric)
            print(f"\n--- {metric} (val set) ---")
            print(pivot.round(4).to_string())
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Figures — use first ticker's history as representative cumulative curves
    # -----------------------------------------------------------------------
    # (ablation_lambda.py focuses on the selection table; detailed per-ticker
    #  plots are generated by the main training runs)

    # Simple summary bar: mean invest_rate and mean Sharpe per lambda
    lam_df  = pd.DataFrame(lam_stats)
    lam_labels = [str(l) for l in lam_df["lam"]]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].bar(lam_labels, lam_df["frac_investing"], color="steelblue", edgecolor="black")
    axes[0].axhline(min_ticker_frac, color="red", linestyle="--", linewidth=1.2, label=f"{min_ticker_frac:.0%} threshold")
    axes[0].set_xlabel("Lambda")
    axes[0].set_ylabel(f"Fraction of tickers with invest_rate >= {invest_threshold:.0%}")
    axes[0].set_title("Eligibility Check")
    axes[0].legend()

    axes[1].bar(lam_labels, lam_df["mean_val_sharpe"], color="mediumseagreen", edgecolor="black")
    axes[1].set_xlabel("Lambda")
    axes[1].set_ylabel("Mean Val Sharpe")
    axes[1].set_title(f"Mean Val Sharpe (selected: {chosen_lam})")
    axes[1].axvline(lam_labels.index(str(chosen_lam)), color="red", linestyle="--", linewidth=1.2)

    plt.suptitle("Lambda Ablation — All Tickers (Validation Set)", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "ablation_lambda_bar.png")
    plt.savefig(p, dpi=300)
    plt.close()
    print(f"\nFigure saved -> {p}")


if __name__ == "__main__":
    main()

# =============================================================================
# FILE SUMMARY
# =============================================================================
# Runs the lambda ablation sweep over all tickers on the 2023 validation set.
# Each (ticker, lambda) is evaluated across all seeds in config.SEEDS and
# metrics are averaged before selection.
# Selects ONE global lambda (best mean val Sharpe where >= 50% of tickers invest
# on >= 5% of days) and writes it to selected_lambda.json.
#
# Key outputs:
#   outputs/ablation_lambda.csv    -- full val table (ticker x lambda x metrics)
#   outputs/selected_lambda.json   -- {"lambda": <chosen>}
#   figures/ablation_lambda_bar.png
# =============================================================================
