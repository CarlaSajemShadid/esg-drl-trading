"""
make_lncs_figures.py
Read the saved CSVs from outputs_v3/ and draw every figure in Springer LNCS
style into figures_lncs/.  Each figure is saved as a vector PDF and an 800 dpi PNG.

LNCS style applied
------------------
  Width      : 4.8 in (LNCS textwidth); never taller than 6.5 in
  Font       : Times New Roman, 8-9 pt; never below 6 pt
  Titles     : none inside figures
  Axis labels: full words with units
  Spines     : left and bottom only
  B/W safe   : solid / dashed / dotted line styles; markers on multi-line plots;
               hatching on bars — no colour-only distinctions

Figures generated
-----------------
  1.  ablation_beta_bar
  2.  ablation_lambda_bar
  3.  ablation_lambda_reward   (needs ablation_lambda_histories.csv)
  4-12. cumulative_reward_{ticker}_eval  (x9 single-agent tickers)
  13. cumulative_reward_MARL_eval
  14. sector_invest_rate
  15. sector_esg_vs_invest
  16. single_vs_marl_bar
  17. oil_cumulative_reward    (needs oil_histories.csv)
  18. cumulative_reward_grid_eval  (3x3 panel, labeled (a)-(i))

Usage
-----
    python src/make_lncs_figures.py
    python src/make_lncs_figures.py --out_dir outputs_v3 --fig_dir figures_lncs
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# LNCS rcParams
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":           8,
    "axes.labelsize":      9,
    "axes.titlesize":      8,
    "xtick.labelsize":     8,
    "ytick.labelsize":     8,
    "legend.fontsize":     7,
    "legend.frameon":      False,
    "figure.dpi":          150,
    "savefig.dpi":         800,
    "savefig.bbox":        "tight",
    "axes.linewidth":      0.6,
    "xtick.major.width":   0.6,
    "ytick.major.width":   0.6,
    "lines.linewidth":     1.2,
    "patch.linewidth":     0.6,
    "hatch.linewidth":     0.5,
})

LNCS_W   = 4.8    # textwidth in inches
LNCS_H   = 3.0    # default single-panel height
LNCS_MAX = 6.5    # hard maximum height

SINGLE_TICKERS = ["AAPL", "COP", "CVX", "JPM", "MPC", "MSFT", "NVDA", "VLO", "XOM"]
MARL_TICKERS   = SINGLE_TICKERS
SVM_TICKERS    = SINGLE_TICKERS   # v5: single vs MARL covers all 9 tickers
OIL_TICKERS    = ["XOM", "CVX", "COP", "MPC", "VLO"]

# ---------------------------------------------------------------------------
# B/W style sets
# ---------------------------------------------------------------------------

# 4 distinguishable line styles for multi-line plots (lambda ablation, etc.)
LINE4 = [
    {"color": "black", "linestyle": "-",   "linewidth": 1.2},
    {"color": "black", "linestyle": "--",  "linewidth": 1.2},
    {"color": "black", "linestyle": ":",   "linewidth": 1.4},
    {"color": "black", "linestyle": "-.",  "linewidth": 1.2},
]

# 2 styles for RF vs DQN line plots (oil panels, single vs MARL)
LINE2 = [
    {"color": "black", "linestyle": "-",  "linewidth": 1.2},   # RF / Single
    {"color": "black", "linestyle": "--", "linewidth": 1.2},   # DQN / MARL
]

# 9 styles for MARL all-ticker plot (3 linestyles x 3 markers)
LINE9 = []
for _ls in ["-", "--", ":"]:
    for _mk, _ms in [("o", 3.5), ("s", 3.5), ("^", 4)]:
        LINE9.append({
            "color": "black", "linestyle": _ls,
            "marker": _mk, "markersize": _ms,
            "markevery": 0.18, "markerfacecolor": "white",
            "markeredgewidth": 0.7, "linewidth": 0.9,
        })

# 4 bar styles (grayscale gradient + hatch for lightest)
BAR4 = [
    {"facecolor": "0.05", "edgecolor": "black"},
    {"facecolor": "0.40", "edgecolor": "black"},
    {"facecolor": "0.68", "edgecolor": "black"},
    {"facecolor": "white", "edgecolor": "black", "hatch": "////"},
]

# 2 bar styles for grouped RF vs DQN / Single vs MARL
BAR2 = [
    {"facecolor": "0.60", "edgecolor": "black"},            # first series
    {"facecolor": "white", "edgecolor": "black", "hatch": "////"},  # second series
]

# scatter markers for 2-class plots
SCATTER2 = [
    {"marker": "o", "color": "black", "s": 35, "edgecolors": "black", "linewidths": 0.5, "zorder": 3},
    {"marker": "s", "color": "white", "s": 35, "edgecolors": "black", "linewidths": 0.8, "zorder": 3},
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def seed_mean_cum_reward(out_dir, prefix, ticker):
    """Mean cumulative reward across seeds from {prefix}_{ticker}_seed*.csv (v5 layout).
    Falls back to the old single-file {prefix}_{ticker}.csv layout."""
    paths = sorted(glob.glob(os.path.join(out_dir, f"{prefix}_{ticker}_seed*.csv")))
    if not paths:
        paths = [os.path.join(out_dir, f"{prefix}_{ticker}.csv")]
    cums = [pd.read_csv(p)["reward"].cumsum().values for p in paths]
    n = min(len(c) for c in cums)
    return np.mean([c[:n] for c in cums], axis=0), len(paths)


def save(fig, stem, rect=None):
    """Save as vector PDF + 800 dpi PNG. `rect` reserves room for a figure-level legend."""
    fig.tight_layout(rect=rect) if rect else fig.tight_layout()
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=800)
    plt.close(fig)
    base = os.path.basename(stem)
    print(f"  Saved -> {base}.pdf / {base}.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--fig_dir", default=None)
    args = parser.parse_args()

    BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUT_DIR     = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(BASE, "outputs_v3")
    FIGURES_DIR = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(BASE, "figures_lncs")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    def p(name):
        return os.path.join(OUT_DIR, name)

    def fp(name):
        return os.path.join(FIGURES_DIR, name)

    missing_data = []

    # -----------------------------------------------------------------------
    # 1. ablation_beta_bar
    # -----------------------------------------------------------------------
    print("\n[1] ablation_beta_bar")
    if os.path.exists(p("ablation_beta.csv")):
        df          = pd.read_csv(p("ablation_beta.csv"))
        beta_labels = [str(b) for b in df["beta"]]

        fig, axes = plt.subplots(1, 2, figsize=(LNCS_W, 2.4))
        for i, (ax, col, ylabel) in enumerate(zip(axes,
                ["avg_invest_rate", "avg_invest_count"],
                ["Mean Investment Rate", "Mean Simultaneous Investors Per Day"])):
            bars = ax.bar(beta_labels, df[col], edgecolor="black", linewidth=0.6)
            for bar, style in zip(bars, BAR4):
                bar.set_facecolor(style["facecolor"])
                if "hatch" in style:
                    bar.set_hatch(style["hatch"])
            ax.set_xlabel("Crowding Penalty Weight (β)")
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, df[col].max() * 1.3)
            _clean(ax)
        save(fig, fp("ablation_beta_bar"))
    else:
        print("  SKIPPED (ablation_beta.csv absent — beta ablation not run yet)")
        missing_data.append("ablation_beta_bar — needs ablation_beta.csv")

    # -----------------------------------------------------------------------
    # 1b. ablation_beta_reward  (LNCS redraw of ablation_beta.py's figure 1)
    #     Same data: per step, sum the reward of every agent, then cumsum.
    #     Rebuilt from beta_eval_{ticker}_b{beta:.2f}.csv (beta ablation runs
    #     one seed, so these files hold exactly the curve it plots).
    # -----------------------------------------------------------------------
    print("[1b] ablation_beta_reward")
    if os.path.exists(p("ablation_beta.csv")):
        betas  = pd.read_csv(p("ablation_beta.csv"))["beta"].tolist()
        curves = {}
        for b in betas:
            files = [p(f"beta_eval_{t}_b{b:.2f}.csv") for t in MARL_TICKERS]
            files = [f for f in files if os.path.exists(f)]
            if not files:
                continue
            rews = [pd.read_csv(f)["reward"].values for f in files]
            n    = min(len(r) for r in rews)
            curves[b] = np.sum([r[:n] for r in rews], axis=0).cumsum()
        if curves:
            fig, ax = plt.subplots(figsize=(LNCS_W, LNCS_H))
            for (b, curve), style in zip(curves.items(), LINE4):
                ax.plot(curve, label=f"β = {b:g}", **style)
            ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
            ax.set_xlabel("Test Day")
            ax.set_ylabel("Aggregate Cumulative Reward (All Agents)")
            ax.legend(handlelength=2.2)
            _clean(ax)
            save(fig, fp("ablation_beta_reward"))
        else:
            print("  SKIPPED (beta_eval_*_b*.csv absent)")
            missing_data.append("ablation_beta_reward — needs beta_eval_{ticker}_b{beta}.csv")
    else:
        print("  SKIPPED (ablation_beta.csv absent — beta ablation not run yet)")
        missing_data.append("ablation_beta_reward — needs ablation_beta.csv")

    # -----------------------------------------------------------------------
    # 2. ablation_lambda_bar   (v5: rows are ticker x lambda -> mean over tickers)
    # -----------------------------------------------------------------------
    print("[2] ablation_lambda_bar")
    raw = pd.read_csv(p("ablation_lambda.csv"))
    df  = (raw.groupby("lam", as_index=False)[["invest_rate", "avg_esg_invested"]]
              .mean().sort_values("lam"))
    lam_labels = [str(l) for l in df["lam"]]
    esg_vals   = df["avg_esg_invested"].fillna(0)
    lam_json   = os.path.join(BASE, "selected_lambda.json")
    sel_lam    = json.load(open(lam_json))["lambda"] if os.path.exists(lam_json) else None

    fig, axes = plt.subplots(1, 2, figsize=(LNCS_W, 2.4))
    for ax, vals, ylabel in zip(axes,
            [df["invest_rate"], esg_vals],
            ["Mean Investment Rate", "Mean ESG Score (Invested Days)"]):
        bars = ax.bar(lam_labels, vals, edgecolor="black", linewidth=0.6, facecolor="0.68")
        for bar, lam_v in zip(bars, df["lam"]):          # selected lambda in black
            if sel_lam is not None and np.isclose(lam_v, sel_lam):
                bar.set_facecolor("0.05")
        ax.set_xlabel("ESG Penalty Weight (λ)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=7)
        _clean(ax)
    save(fig, fp("ablation_lambda_bar"))

    # -----------------------------------------------------------------------
    # 3. ablation_lambda_reward
    # -----------------------------------------------------------------------
    print("[3] ablation_lambda_reward")
    hist_path = p("ablation_lambda_histories.csv")
    if os.path.exists(hist_path):
        hist   = pd.read_csv(hist_path)
        labels = {"lam=0.0": "λ=0.0", "lam=0.05": "λ=0.05",
                  "lam=0.1": "λ=0.1",  "lam=0.5": "λ=0.5"}
        fig, ax = plt.subplots(figsize=(LNCS_W, LNCS_H))
        for col, style in zip(hist.columns, LINE4):
            ax.plot(hist[col].dropna().values, label=labels.get(col, col), **style)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Test Day")
        ax.set_ylabel("Cumulative ESG-Adjusted Reward")
        ax.legend(title="Lambda", handlelength=1.8, fontsize=7)
        _clean(ax)
        save(fig, fp("ablation_lambda_reward"))
    else:
        print(f"  SKIPPED (ablation_lambda_histories.csv absent)")
        missing_data.append("ablation_lambda_reward — needs ablation_lambda_histories.csv")

    # -----------------------------------------------------------------------
    # 4-12. cumulative_reward_{ticker}_eval  (x9 single-agent)
    # -----------------------------------------------------------------------
    print("[4-12] cumulative_reward_*_eval (single-agent, x9)")
    for ticker in SINGLE_TICKERS:
        cum, n_seeds = seed_mean_cum_reward(OUT_DIR, "single_eval", ticker)
        print(f"  {ticker}: mean over {n_seeds} seed file(s)")
        fig, ax = plt.subplots(figsize=(LNCS_W, LNCS_H))
        ax.plot(cum, color="black", linestyle="-", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Test Day")
        ax.set_ylabel("Cumulative ESG-Adjusted Reward")
        _clean(ax)
        save(fig, fp(f"cumulative_reward_{ticker}_eval"))

    # -----------------------------------------------------------------------
    # 13. cumulative_reward_MARL_eval
    # -----------------------------------------------------------------------
    print("[13] cumulative_reward_MARL_eval")
    fig, ax = plt.subplots(figsize=(LNCS_W, LNCS_H))
    for ticker, style in zip(MARL_TICKERS, LINE9):
        cum, _ = seed_mean_cum_reward(OUT_DIR, "marl_eval", ticker)
        ax.plot(cum, label=ticker, **style)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Test Day")
    ax.set_ylabel("Cumulative ESG-Adjusted Reward")
    ax.legend(ncol=3, fontsize=6, handlelength=1.8)
    _clean(ax)
    save(fig, fp("cumulative_reward_MARL_eval"))

    # -----------------------------------------------------------------------
    # 14. sector_invest_rate
    # -----------------------------------------------------------------------
    print("[14] sector_invest_rate")
    metrics   = pd.read_csv(p("oil_comparison_metrics.csv"))
    pivot     = metrics.pivot_table(index=["sector", "ticker"],
                                    columns="model", values="invest_rate")
    oil_piv   = pivot.loc["Oil"]
    tech_piv  = pivot.loc["Tech"]
    width     = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(LNCS_W, 2.5))
    for ax, piv, xlabel in [
        (axes[0], oil_piv,  "Oil Sector Ticker"),
        (axes[1], tech_piv, "Technology Sector Ticker"),
    ]:
        x = np.arange(len(piv))
        for i, (col, style) in enumerate(zip(["Random Forest", "ESG DQN"], BAR2)):
            ax.bar(x + (i - 0.5) * width, piv[col], width,
                   label=col, linewidth=0.6, **style)
        ax.set_xticks(x)
        ax.set_xticklabels(piv.index, rotation=15)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Investment Rate")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6, handlelength=1.5)
        _clean(ax)
    save(fig, fp("sector_invest_rate"))

    # -----------------------------------------------------------------------
    # 15. sector_esg_vs_invest
    # -----------------------------------------------------------------------
    print("[15] sector_esg_vs_invest")
    dqn_rows = metrics[metrics["model"] == "ESG DQN"].dropna(subset=["avg_esg"])
    rf_rows  = metrics[metrics["model"] == "Random Forest"].dropna(subset=["avg_esg"])

    fig, ax = plt.subplots(figsize=(LNCS_W, LNCS_H))
    for df_s, label, sty in [
        (dqn_rows, "ESG DQN",       SCATTER2[0]),
        (rf_rows,  "Random Forest", SCATTER2[1]),
    ]:
        ax.scatter(df_s["avg_esg"], df_s["invest_rate"], label=label, **sty)
        for _, r in df_s.iterrows():
            ax.annotate(r["ticker"], (r["avg_esg"], r["invest_rate"]),
                        textcoords="offset points", xytext=(4, 2), fontsize=6)
    ax.set_xlabel("Mean ESG Score (Test Period)")
    ax.set_ylabel("Investment Rate")
    ax.legend(fontsize=7, handlelength=1.5)
    _clean(ax)
    save(fig, fp("sector_esg_vs_invest"))

    # -----------------------------------------------------------------------
    # 16. single_vs_marl_bar
    # -----------------------------------------------------------------------
    print("[16] single_vs_marl_bar")
    svm          = pd.read_csv(p("single_vs_marl_metrics.csv"))
    # v5 has one row per (ticker, model, seed) -> mean over seeds
    svm          = svm.groupby(["ticker", "model"], as_index=False)[["total_reward", "invest_rate"]].mean()
    pivot_reward = svm.pivot(index="ticker", columns="model",
                             values="total_reward").reindex(SVM_TICKERS)
    pivot_invest = svm.pivot(index="ticker", columns="model",
                             values="invest_rate").reindex(SVM_TICKERS)
    x     = np.arange(len(SVM_TICKERS))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(LNCS_W, 2.7))
    for ax, piv, ylabel in [
        (axes[0], pivot_reward, "Total ESG-Adjusted Reward"),
        (axes[1], pivot_invest, "Investment Rate"),
    ]:
        for i, (col, style) in enumerate(zip(["Single-Agent DQN", "MARL DQN"], BAR2)):
            ax.bar(x + (i - 0.5) * width, piv[col], width,
                   label=col, linewidth=0.6, **style)
        ax.set_xticks(x)
        # 9 tickers in a half-width panel: rotate so labels don't collide
        ax.set_xticklabels(SVM_TICKERS, rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=7)
        ax.set_xlabel("Stock Ticker Symbol")
        ax.set_ylabel(ylabel)
        ax.axhline(0, color="black", linewidth=0.4, linestyle="--")
        _clean(ax)
    # one shared legend above both panels, clear of every bar
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7,
               handlelength=1.5, bbox_to_anchor=(0.5, 1.0))
    save(fig, fp("single_vs_marl_bar"), rect=(0, 0, 1, 0.92))

    # -----------------------------------------------------------------------
    # 17. oil_cumulative_reward
    # -----------------------------------------------------------------------
    print("[17] oil_cumulative_reward")
    oil_hist_path = p("oil_histories.csv")
    if os.path.exists(oil_hist_path):
        oh    = pd.read_csv(oil_hist_path)
        n_oil = len(OIL_TICKERS)
        panel_h = min(LNCS_MAX / n_oil, 1.3)
        fig, axes = plt.subplots(n_oil, 1, figsize=(LNCS_W, panel_h * n_oil))
        for i, (ax, ticker) in enumerate(zip(axes, OIL_TICKERS)):
            sub     = oh[oh["ticker"] == ticker]
            rf_cum  = sub[sub["model"] == "Random Forest"]["reward"].cumsum().values
            dqn_cum = sub[sub["model"] == "ESG DQN"]["reward"].cumsum().values
            ax.plot(rf_cum,  label="Random Forest", **LINE2[0])
            ax.plot(dqn_cum, label="ESG DQN",       **LINE2[1])
            ax.axhline(0, color="black", linewidth=0.4, linestyle="--")
            ax.text(0.03, 0.94, ticker, transform=ax.transAxes,
                    fontsize=8, va="top", ha="left")
            ax.set_ylabel("Cumulative\nReward", fontsize=7)
            if i == 0:
                ax.legend(fontsize=6, handlelength=1.8, ncol=2)
            _clean(ax)
        axes[-1].set_xlabel("Test Day")
        save(fig, fp("oil_cumulative_reward"))
    else:
        print(f"  SKIPPED (oil_histories.csv absent — run compare_oil.py first)")
        missing_data.append("oil_cumulative_reward — needs oil_histories.csv")

    # -----------------------------------------------------------------------
    # 18. cumulative_reward_grid_eval  (3x3 multipanel, labeled (a)-(i))
    # -----------------------------------------------------------------------
    print("[18] cumulative_reward_grid_eval")
    panel_labels = "abcdefghi"
    grid_h = min(LNCS_MAX, LNCS_W * (8.0 / 7.16))   # scale IEEE ratio to LNCS width
    fig, axes = plt.subplots(3, 3, figsize=(LNCS_W, grid_h))
    for idx, (ax, ticker, letter) in enumerate(
            zip(axes.flat, SINGLE_TICKERS, panel_labels)):
        cum, _ = seed_mean_cum_reward(OUT_DIR, "single_eval", ticker)
        ax.plot(cum, color="black", linestyle="-", linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.35, linestyle="--")
        # panel label above the axes (not inside), so it never sits on the curve
        ax.set_title(f"({letter}) {ticker}", loc="left", fontsize=7, pad=3)
        if idx % 3 == 0:
            ax.set_ylabel("Cum. Reward", fontsize=7)
        if idx >= 6:
            ax.set_xlabel("Test Day", fontsize=7)
        ax.tick_params(labelsize=6)
        _clean(ax)
    save(fig, fp("cumulative_reward_grid_eval"))

    # -----------------------------------------------------------------------
    # 19. training curves  (redrawn from train_history CSVs; no titles)
    #     Same content as train.py / train_marl.py produced: one curve per
    #     ticker x seed; MARL = aggregate of all agents, last seed only.
    # -----------------------------------------------------------------------
    print("[19] training_curve_*")

    def _train_curve(rewards, stem, ylabel):
        fig, ax = plt.subplots(figsize=(LNCS_W, 2.4))
        ax.plot(rewards, color="0.55", linewidth=0.7, label="Episode reward")
        if len(rewards) >= 20:
            ax.plot(pd.Series(rewards).rolling(20).mean(), color="black",
                    linewidth=1.4, label="20-episode moving average")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7, handlelength=1.8)
        _clean(ax)
        save(fig, fp(stem))

    n_curves = 0
    for path in sorted(glob.glob(p("train_history_*_seed*.csv"))):
        name = os.path.basename(path)[len("train_history_"):-4]   # e.g. AAPL_seed42
        if name.startswith("marl_"):
            continue
        _train_curve(pd.read_csv(path)["reward"].values, f"training_curve_{name}",
                     "Total Episode Reward")
        n_curves += 1
    marl_paths = sorted(glob.glob(p("train_history_marl_*_seed*.csv")))
    if marl_paths:
        last_seed = max(int(f.rsplit("seed", 1)[1][:-4]) for f in marl_paths)
        files = [f for f in marl_paths if f.endswith(f"seed{last_seed}.csv")]
        agg = np.sum([pd.read_csv(f)["reward"].values for f in files], axis=0)
        _train_curve(agg, "training_curve_MARL",
                     "Total Episode Reward (All Agents)")
        print(f"  MARL curve: {len(files)} agents, seed {last_seed}")
        n_curves += 1
    print(f"  {n_curves} training curves drawn")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    if missing_data:
        print("\n  Could not generate:")
        for m in missing_data:
            print(f"    - {m}")
    print(f"\nDone. {FIGURES_DIR}")


if __name__ == "__main__":
    main()
