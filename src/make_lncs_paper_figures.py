"""
make_lncs_paper_figures.py
Three figures for the LNCS LaTeX paper, in the same style as the other
figures in figures_v5_lncs/ (Times, black/grey, hatching, no titles, 4.8 in wide):

  architecture.pdf               Fig. 1  system architecture (vector redraw)
  summary_sharpe_invest_bar.pdf  Fig. 9  baselines on AAPL (PDF of the existing PNG,
                                         error bars = SD over seeds 42-44)
  training_curves_grid.pdf       Fig. A1 all 27 single-agent training curves
  cumulative_reward_MARL_eval_panels.pdf
                                 Fig. 5  MARL cumulative reward, two panels with
                                         end-of-line ticker labels (mean of seeds 42-44)

Reads outputs_v5/ only.  Run from the project root:
    python src/make_lncs_paper_figures.py            # all figures
    python src/make_lncs_paper_figures.py fig5       # only Fig. 5
"""

import sys

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
OUT  = os.path.join(BASE, "outputs_v5")
FIG  = os.path.join(BASE, "figures_v5_lncs")

TICKERS = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "CVX", "COP", "MPC", "VLO"]
SEEDS   = [42, 43, 44]

matplotlib.rcParams.update({
    "font.family":     "serif",
    "font.serif":      ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":        8,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  7,
    "legend.frameon":   False,
    "axes.linewidth":   0.6,
    "lines.linewidth":  1.2,
    "patch.linewidth":  0.6,
    "hatch.linewidth":  0.5,
    "mathtext.fontset": "stix",
    "pdf.fonttype":     42,
})


PREVIEW_DIR = os.environ.get("FIG_PREVIEW_DIR")   # optional: PNG previews go here


def save(fig, name):
    stem = os.path.join(FIG, name)
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    if PREVIEW_DIR:
        fig.savefig(os.path.join(PREVIEW_DIR, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", stem + ".pdf")


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# Fig. 1  architecture
# ---------------------------------------------------------------------------
def architecture():
    W, H = 4.8, 2.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    bw, bh = 1.46, 0.62
    xs = [0.80, 2.40, 4.00]           # column centres
    y_top, y_bot, y_bar = 1.93, 0.98, 0.25

    def box(cx, cy, title, lines, lw=0.6, fc="white"):
        ax.add_patch(FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh,
                     boxstyle="round,pad=0,rounding_size=0.05",
                     fc=fc, ec="black", lw=lw, zorder=2))
        x0 = cx - bw / 2 + 0.07
        ax.text(x0, cy + bh / 2 - 0.10, title, ha="left", va="top",
                fontsize=7.2, fontweight="bold", zorder=3)
        ax.text(x0, cy + bh / 2 - 0.25, "\n".join(lines), ha="left", va="top",
                fontsize=6.3, linespacing=1.25, zorder=3)

    def arrow(p, q, **kw):
        ax.annotate("", xy=q, xytext=p,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black",
                                    mutation_scale=7, shrinkA=0, shrinkB=0, **kw),
                    zorder=1)

    box(xs[0], y_top, "Data",
        ["Yahoo Finance daily prices",
         "9 stocks: tech, finance, oil",
         "Annual ESG scores (by hand)"])
    box(xs[1], y_top, "State features (6)",
        ["Lagged return, volatility,",
         "volume z-score, momentum,",
         "ESG score; scaled on train"])
    box(xs[2], y_top, "Trading environment",
        ["Each day: invest or stay out",
         r"Reward = return $-$ $\lambda$(1 $-$ ESG)$\sigma$",
         r"MARL also $-$ $\beta$ $\cdot$ others $\cdot$ $\sigma$"],
        lw=1.4, fc="0.93")
    box(xs[0], y_bot, "Baselines",
        ["Logistic regression",
         "Random forest, MLP",
         "DQN with no ESG penalty"])
    box(xs[1], y_bot, "Evaluation on 2024",
        [r"Greedy policy ($\varepsilon$ = 0)",
         "Reward, Sharpe-like ratio,",
         "invest rate, drawdown"])
    box(xs[2], y_bot, "DQN agents",
        ["Single agent: 1 DQN per stock",
         "MARL: 9 independent DQNs",
         "Replay buffer, target network"])

    # top row left -> right
    arrow((xs[0] + bw / 2, y_top), (xs[1] - bw / 2, y_top))
    arrow((xs[1] + bw / 2, y_top), (xs[2] - bw / 2, y_top))
    # state features -> baselines (elbow)
    ym = (y_top - bh / 2 + y_bot + bh / 2) / 2
    ax.plot([xs[1], xs[1], xs[0]], [y_top - bh / 2, ym, ym], color="black", lw=0.6, zorder=1)
    arrow((xs[0], ym), (xs[0], y_bot + bh / 2))
    # environment <-> DQN agents
    arrow((xs[2] - 0.22, y_top - bh / 2), (xs[2] - 0.22, y_bot + bh / 2))
    arrow((xs[2] + 0.22, y_bot + bh / 2), (xs[2] + 0.22, y_top - bh / 2))
    ax.text(xs[2] - 0.27, ym, "state, reward", ha="right", va="center", fontsize=6.5)
    ax.text(xs[2] + 0.27, ym, "action", ha="left", va="center", fontsize=6.5)
    # bottom row into evaluation
    arrow((xs[0] + bw / 2, y_bot), (xs[1] - bw / 2, y_bot))
    arrow((xs[2] - bw / 2, y_bot), (xs[1] + bw / 2, y_bot))

    # split bar
    bar_w = xs[2] + bw / 2 - (xs[0] - bw / 2)
    ax.add_patch(FancyBboxPatch((xs[0] - bw / 2, y_bar - 0.13), bar_w, 0.26,
                 boxstyle="round,pad=0,rounding_size=0.04",
                 fc="0.88", ec="black", lw=0.6))
    ax.text(W / 2, y_bar,
            r"Train through 2022  $\cdot$  Validate 2023 (choose $\lambda$)  $\cdot$  Test 2024 (251 days)",
            ha="center", va="center", fontsize=7)
    save(fig, "architecture")


# ---------------------------------------------------------------------------
# Fig. 9  baselines on AAPL
# ---------------------------------------------------------------------------
def baselines_aapl():
    s = pd.read_csv(os.path.join(OUT, "summary_metrics.csv"), index_col=0)
    m = pd.read_csv(os.path.join(OUT, "single_vs_marl_metrics.csv"))
    esg = m[(m.ticker == "AAPL") & (m.model == "Single-Agent DQN")]

    names  = ["Logistic\nRegression", "Random\nForest", "Multilayer\nPerceptron",
              "Non-ESG Deep\nQ-Network", "ESG Deep\nQ-Network"]
    rows   = ["Logistic Regression", "Random Forest", "MLP", "Non-ESG DQN"]
    sharpe = [s.loc[r, "sharpe_like"] for r in rows] + [esg.sharpe_like.mean()]
    inv    = [s.loc[r, "invest_rate"] for r in rows] + [esg.invest_rate.mean()]
    sh_err = [0, 0, 0, 0, esg.sharpe_like.std()]      # SD over seeds 42-44
    in_err = [0, 0, 0, 0, esg.invest_rate.std()]

    fig, ax = plt.subplots(figsize=(4.8, 2.95))
    x, w = np.arange(len(names)), 0.36
    ax.bar(x - w / 2, sharpe, w, color="0.35", edgecolor="black", label="Sharpe-like ratio")
    ax.bar(x + w / 2, inv, w, color="white", edgecolor="black", hatch="///", label="Investment rate")
    ax.errorbar([x[-1] - w / 2], [sharpe[-1]], yerr=[sh_err[-1]], fmt="none", ecolor="black", capsize=3, lw=0.8)
    ax.errorbar([x[-1] + w / 2], [inv[-1]], yerr=[in_err[-1]], fmt="none", ecolor="black", capsize=3, lw=0.8)
    for i in range(len(names)):
        ax.text(x[i] - w / 2, sharpe[i] + sh_err[i] + 0.015, f"{sharpe[i]:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + w / 2, inv[i] + in_err[i] + 0.015, f"{inv[i]:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Value on AAPL Test Set"); ax.set_xlabel("Model")
    ax.legend(loc="upper left")
    _clean(ax)
    fig.tight_layout()
    save(fig, "summary_sharpe_invest_bar")


# ---------------------------------------------------------------------------
# Fig. A1  27 single-agent training curves
# ---------------------------------------------------------------------------
def training_grid():
    fig, axes = plt.subplots(len(TICKERS), len(SEEDS), figsize=(4.8, 7.6), sharex=True)
    for i, t in enumerate(TICKERS):
        for j, seed in enumerate(SEEDS):
            ax = axes[i, j]
            h = pd.read_csv(os.path.join(OUT, f"train_history_{t}_seed{seed}.csv"))
            ma = h["reward"].rolling(20).mean()
            ax.plot(h["episode"], h["reward"], color="0.6", lw=0.5)
            ax.plot(h["episode"], ma, color="black", lw=1.0)
            ax.set_title(f"{t}, seed {seed}", loc="left", fontsize=6.5, pad=1.5)
            ax.tick_params(labelsize=6, length=2, pad=1)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.set_xlim(0, 101)
            _clean(ax)
            if i == len(TICKERS) - 1:
                ax.set_xlabel("Training episode", fontsize=7.5)
    fig.supylabel("Total episode reward", fontsize=8, x=0.01)
    h1, = axes[0, 0].plot([], [], color="0.6", lw=0.5, label="Episode reward")
    h2, = axes[0, 0].plot([], [], color="black", lw=1.0, label="20-episode moving average")
    fig.legend(handles=[h1, h2], loc="upper center", ncol=2, fontsize=7,
               bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0.02, 0, 1, 0.98), h_pad=0.4, w_pad=0.6)
    save(fig, "training_curves_grid")


# ---------------------------------------------------------------------------
# Fig. 5  MARL cumulative reward, two panels, direct labels
# ---------------------------------------------------------------------------
def _spread_labels(ys, gap):
    """Return label positions in the same order as ys, nudged so that no two
    are closer than `gap`, staying centred on the original values."""
    order = np.argsort(ys)
    y = np.array(ys, dtype=float)[order]

    # Merge crowded neighbours into clusters; each cluster is stacked `gap`
    # apart and centred on the mean of its line ends. A label with enough room
    # stays exactly at its line end.
    def start(cl):
        return y[cl].mean() - gap * (len(cl) - 1) / 2

    clusters = [[k] for k in range(len(y))]
    changed = True
    while changed:
        changed = False
        merged = [clusters[0]]
        for cl in clusters[1:]:
            prev = merged[-1]
            if start(cl) < start(prev) + gap * len(prev):   # overlaps the one below
                merged[-1] = prev + cl
                changed = True
            else:
                merged.append(cl)
        clusters = merged

    pos = np.empty_like(y)
    for cl in clusters:
        for i, k in enumerate(cl):
            pos[k] = y[k] if len(cl) == 1 else start(cl) + gap * i
    out = np.empty_like(pos)
    out[order] = pos
    return out


def marl_cumulative_panels():
    groups = [("(a) Technology and finance", ["AAPL", "MSFT", "NVDA", "JPM"]),
              ("(b) Oil and refining",       ["XOM", "CVX", "COP", "MPC", "VLO"])]
    # black/grey + line style, so every line is distinct in grayscale
    styles = [dict(color="black", ls="-",  lw=1.1),
              dict(color="black", ls="--", lw=1.1),
              dict(color="0.55",  ls="-",  lw=1.3),
              dict(color="black", ls=":",  lw=1.3),
              dict(color="0.55",  ls="--", lw=1.3)]

    curves = {}
    for t in TICKERS:
        cums = [pd.read_csv(os.path.join(OUT, f"marl_eval_{t}_seed{s}.csv"))["reward"].cumsum().values
                for s in SEEDS]
        curves[t] = np.mean(cums, axis=0)            # same as the original Fig. 5

    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.7), sharey=True)
    lo = min(c.min() for c in curves.values())
    hi = max(c.max() for c in curves.values())
    pad = 0.06 * (hi - lo)
    for ax in axes:
        ax.set_ylim(lo - pad, hi + pad)
    fig.subplots_adjust(left=0.13, right=0.90, bottom=0.25, top=0.97, wspace=0.42)

    # minimum label spacing in data units: 8 pt text plus a little air
    ax_h_pt = axes[0].get_position().height * fig.get_figheight() * 72
    gap = 9.0 / ax_h_pt * (hi - lo + 2 * pad)

    for ax, (title, tickers) in zip(axes, groups):
        ends = []
        for t, st in zip(tickers, styles):
            c = curves[t]
            ax.plot(np.arange(len(c)), c, **st)
            ends.append(c[-1])
        x_end = len(curves[tickers[0]]) - 1
        for t, y_lab, y_end in zip(tickers, _spread_labels(ends, gap), ends):
            ax.text(x_end + 6, y_lab, t, fontsize=8, va="center", ha="left", clip_on=False)
            if abs(y_lab - y_end) > 1e-9:            # short leader when nudged
                ax.plot([x_end + 1, x_end + 5], [y_end, y_lab], color="0.4", lw=0.5, clip_on=False)
        ax.axhline(0, color="black", lw=0.5, ls="--")
        ax.set_xlim(0, x_end)
        ax.set_xticks([0, 50, 100, 150, 200, 250])
        ax.set_xlabel("Test Day")
        ax.text(0.5, -0.25, title, transform=ax.transAxes, ha="center", va="top", fontsize=9)
        _clean(ax)
    axes[0].set_ylabel("Cumulative ESG-Adjusted Reward")
    stem = os.path.join(FIG, "cumulative_reward_MARL_eval_panels")
    fig.savefig(stem + ".pdf")                       # fixed layout: no bbox cropping
    if PREVIEW_DIR:
        fig.savefig(os.path.join(PREVIEW_DIR, "cumulative_reward_MARL_eval_panels.png"), dpi=200)
    plt.close(fig)
    print("saved", stem + ".pdf")
    for t in TICKERS:
        print(f"  {t}: final {curves[t][-1]:+.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["fig5"]:
        marl_cumulative_panels()
    else:
        architecture()
        baselines_aapl()
        training_grid()
        marl_cumulative_panels()
