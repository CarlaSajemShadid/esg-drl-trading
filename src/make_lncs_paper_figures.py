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
  oil_cumulative_reward_v2.pdf   Fig. 6  ESG DQN vs random forest, five oil/refining
                                         panels, shared y label, legend on top
  sector_esg_vs_invest_v2.pdf    Fig. 8  ESG score vs investment rate, labels placed
                                         so none overlap or are clipped

Each figure is drawn at the size it is printed in the paper (4.8 in wide), so
the font sizes set here are the printed sizes (all >= 7 pt).

Reads outputs_v5/ only.  Run from the project root:
    python src/make_lncs_paper_figures.py              # all figures
    python src/make_lncs_paper_figures.py fig5 fig6    # only the named ones
                                       (names: fig1 fig5 fig6 fig8 fig9 figA1)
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
    # Drawn at printed size (4.8 in = LNCS text width); all text >= 7 pt.
    W, H = 4.8, 2.6
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    bw, bh = 1.50, 0.74
    xs = [0.80, 2.40, 4.00]           # column centres
    y_top, y_bot, y_bar = 2.17, 1.15, 0.24
    boxes = []                        # (patch, [texts]) to check that text fits

    def box(cx, cy, title, lines, lw=0.6, fc="white"):
        patch = FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh,
                               boxstyle="round,pad=0,rounding_size=0.05",
                               fc=fc, ec="black", lw=lw, zorder=2)
        ax.add_patch(patch)
        x0 = cx - bw / 2 + 0.07
        t1 = ax.text(x0, cy + bh / 2 - 0.09, title, ha="left", va="top",
                     fontsize=8, fontweight="bold", zorder=3)
        t2 = ax.text(x0, cy + bh / 2 - 0.27, "\n".join(lines), ha="left", va="top",
                     fontsize=7.2, linespacing=1.25, zorder=3)
        boxes.append((patch, [t1, t2]))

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
    ax.text(xs[2] - 0.27, ym, "state, reward", ha="right", va="center", fontsize=7.5)
    ax.text(xs[2] + 0.27, ym, "action", ha="left", va="center", fontsize=7.5)
    # bottom row into evaluation
    arrow((xs[0] + bw / 2, y_bot), (xs[1] - bw / 2, y_bot))
    arrow((xs[2] - bw / 2, y_bot), (xs[1] + bw / 2, y_bot))

    # split bar
    bar_w = xs[2] + bw / 2 - (xs[0] - bw / 2)
    ax.add_patch(FancyBboxPatch((xs[0] - bw / 2, y_bar - 0.14), bar_w, 0.28,
                 boxstyle="round,pad=0,rounding_size=0.04",
                 fc="0.88", ec="black", lw=0.6))
    ax.text(W / 2, y_bar,
            r"Train through 2022  $\cdot$  Validate 2023 (choose $\lambda$)  $\cdot$  Test 2024 (251 days)",
            ha="center", va="center", fontsize=8)

    # every text block must sit inside its box
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for patch, texts in boxes:
        pb = patch.get_window_extent(r)
        for t in texts:
            tb = t.get_window_extent(r)
            if tb.x1 > pb.x1 - 2 or tb.y0 < pb.y0 + 2:
                raise RuntimeError(f"text does not fit its box: {t.get_text()[:30]!r}")
    _save_fixed(fig, "architecture")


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
    # Drawn at its printed size (full text width, most of a page), so these
    # font sizes are the printed sizes. Each row (one stock) shares a y axis,
    # so tick numbers appear only in the left column, and titles are centred
    # so they cannot run into the y tick numbers.
    fig, axes = plt.subplots(len(TICKERS), len(SEEDS), figsize=(4.8, 5.95),
                             sharex=True, sharey="row")
    for i, t in enumerate(TICKERS):
        for j, seed in enumerate(SEEDS):
            ax = axes[i, j]
            h = pd.read_csv(os.path.join(OUT, f"train_history_{t}_seed{seed}.csv"))
            ma = h["reward"].rolling(20).mean()
            ax.plot(h["episode"], h["reward"], color="0.6", lw=0.5)
            ax.plot(h["episode"], ma, color="black", lw=1.0)
            ax.set_title(f"{t}, seed {seed}", loc="center", fontsize=8, pad=2.5)
            ax.tick_params(labelsize=7.5, length=2, pad=1.5)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.set_xlim(0, 101)
            ax.set_xticks([0, 50, 100])
            _clean(ax)
            if i == len(TICKERS) - 1:
                ax.set_xlabel("Training episode", fontsize=8.5)
    fig.supylabel("Total episode reward", fontsize=9, x=0.01)
    h1, = axes[0, 0].plot([], [], color="0.6", lw=0.5, label="Episode reward")
    h2, = axes[0, 0].plot([], [], color="black", lw=1.0, label="20-episode moving average")
    fig.legend(handles=[h1, h2], loc="upper center", ncol=2, fontsize=8,
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0.02, 0, 1, 0.965), h_pad=0.5, w_pad=0.9)
    _save_fixed(fig, "training_curves_grid")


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


# ---------------------------------------------------------------------------
# Fig. 6  ESG DQN vs random forest on oil and refining stocks
# ---------------------------------------------------------------------------
def oil_dqn_vs_rf():
    # oil_histories.csv: per-day reward of the random forest and of the ESG DQN
    # (DQN reward = mean over seeds 42-44, written by compare_oil.py)
    h = pd.read_csv(os.path.join(OUT, "oil_histories.csv"))
    oil = ["XOM", "CVX", "COP", "MPC", "VLO"]

    fig, axes = plt.subplots(len(oil), 1, figsize=(4.8, 5.6), sharex=True)
    for ax, t in zip(axes, oil):
        sub = h[h["ticker"] == t]
        rf = sub[sub["model"] == "Random Forest"]["reward"].cumsum().values
        dq = sub[sub["model"] == "ESG DQN"]["reward"].cumsum().values
        ax.plot(rf, color="black", ls="-", lw=1.1, label="Random forest")
        ax.plot(dq, color="black", ls="--", lw=1.1, label="ESG DQN")
        ax.axhline(0, color="black", lw=0.4, ls=":")
        # ticker as a title above the panel, so it never sits on a line
        ax.set_title(t, loc="left", fontsize=9, pad=2)
        ax.tick_params(labelsize=8)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlim(0, len(rf) - 1)
        _clean(ax)
    axes[-1].set_xlabel("Test Day", fontsize=9)
    fig.supylabel("Cumulative ESG-Adjusted Reward", fontsize=9, x=0.015)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8,
               bbox_to_anchor=(0.55, 0.995), frameon=False)
    fig.tight_layout(rect=(0.03, 0, 1, 0.955), h_pad=0.6)
    _save_fixed(fig, "oil_cumulative_reward_v2")


# ---------------------------------------------------------------------------
# Fig. 8  ESG score vs investment rate
# ---------------------------------------------------------------------------
def _place_labels(ax, fig, points, texts, fontsize=8, blocked=()):
    """Greedy label placement in display space: try offsets around each point,
    keep the first spot that overlaps no marker, no placed label, no blocked
    box (e.g. the legend), and stays inside the axes. Far placements get a
    short leader line."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_disp = ax.transData.transform
    ax_box = ax.get_window_extent(renderer)
    pts_disp = [to_disp(p) for p in points]
    marker_r = 4.5 * fig.dpi / 72                      # marker half-size, px
    placed = [tuple(b) for b in blocked]
    near = [(6, 0), (-6, 0), (0, 7), (0, -7), (6, 6), (-6, 6), (6, -6), (-6, -6)]
    far = [(dx * k, dy * k) for k in (2, 3, 4) for dx, dy in
           [(8, 0), (-8, 0), (0, 8), (0, -8), (8, 8), (-8, 8), (8, -8), (-8, -8)]]
    for (x, y), txt, pd_ in zip(points, texts, pts_disp):
        t = ax.text(x, y, txt, fontsize=fontsize)
        w = t.get_window_extent(renderer).width
        hgt = t.get_window_extent(renderer).height
        t.remove()
        chosen = None
        for dx_pt, dy_pt in near + far:
            dx, dy = dx_pt * fig.dpi / 72, dy_pt * fig.dpi / 72
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            x0 = pd_[0] + dx - (0 if ha == "left" else w if ha == "right" else w / 2)
            y0 = pd_[1] + dy - (0 if va == "bottom" else hgt if va == "top" else hgt / 2)
            box = (x0, y0, x0 + w, y0 + hgt)
            inside = (box[0] >= ax_box.x0 and box[2] <= ax_box.x1 and
                      box[1] >= ax_box.y0 and box[3] <= ax_box.y1)
            hits_label = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                             for b in placed)
            hits_marker = any(not (box[2] < px - marker_r or box[0] > px + marker_r or
                                   box[3] < py - marker_r or box[1] > py + marker_r)
                              for px, py in pts_disp)
            if inside and not hits_label and not hits_marker:
                chosen = (dx_pt, dy_pt, ha, va, box)
                break
        if chosen is None:
            raise RuntimeError(f"no free spot for label {txt}")
        dx_pt, dy_pt, ha, va, box = chosen
        placed.append(box)
        ax.annotate(txt, (x, y), xytext=(dx_pt, dy_pt), textcoords="offset points",
                    ha=ha, va=va, fontsize=fontsize,
                    arrowprops=(dict(arrowstyle="-", lw=0.5, color="0.35", shrinkA=0, shrinkB=3)
                                if abs(dx_pt) > 8 or abs(dy_pt) > 8 else None))


def esg_vs_invest():
    m = pd.read_csv(os.path.join(OUT, "oil_comparison_metrics.csv"))
    dqn = m[m["model"] == "ESG DQN"]
    rf = m[m["model"] == "Random Forest"]

    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    ax.scatter(dqn["avg_esg"], dqn["invest_rate"], s=36, marker="o", color="black",
               label="ESG DQN", zorder=3)
    ax.scatter(rf["avg_esg"], rf["invest_rate"], s=36, marker="s", facecolor="white",
               edgecolor="black", linewidth=0.9, label="Random forest", zorder=3)
    ax.set_xlim(0.30, 0.92)
    ax.set_ylim(0.0, 0.95)
    ax.set_xlabel("Mean ESG Score (Test Period)", fontsize=9)
    ax.set_ylabel("Investment Rate", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0.62, 1.0))
    _clean(ax)
    fig.tight_layout()
    pts = list(zip(dqn["avg_esg"], dqn["invest_rate"])) + list(zip(rf["avg_esg"], rf["invest_rate"]))
    names = list(dqn["ticker"]) + list(rf["ticker"])
    fig.canvas.draw()                                 # reserve the legend area
    leg = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    _place_labels(ax, fig, pts, names, blocked=[(leg.x0, leg.y0, leg.x1, leg.y1)])
    _save_fixed(fig, "sector_esg_vs_invest_v2")


def check_text(fig, name):
    """Report the smallest font and any overlapping pair of visible text items
    (titles, tick labels, axis labels, legend entries, annotations), and any
    text that falls outside the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    # matplotlib keeps Text objects for ticks outside the visible range but
    # does not draw them; leave those out
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = 1e-9 * max(1.0, abs(hi - lo))
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - eps <= tick.get_loc() <= hi + eps):
                    hidden.update({id(tick.label1), id(tick.label2)})
    items = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        if bb.width < 1 or bb.height < 1:
            continue
        items.append((t.get_text(), t.get_fontsize(), bb))
    fig_bb = fig.bbox
    overlaps = [(a[0], b[0]) for i, a in enumerate(items) for b in items[i + 1:]
                if a[2].overlaps(b[2])
                and min(a[2].x1, b[2].x1) - max(a[2].x0, b[2].x0) > 0.5
                and min(a[2].y1, b[2].y1) - max(a[2].y0, b[2].y0) > 0.5]
    outside = [s for s, _, bb in items if bb.x0 < fig_bb.x0 - 0.5 or bb.x1 > fig_bb.x1 + 0.5
               or bb.y0 < fig_bb.y0 - 0.5 or bb.y1 > fig_bb.y1 + 0.5]
    print(f"  [{name}] {len(items)} text items, smallest {min(s for _, s, _ in items):.1f} pt, "
          f"overlapping pairs: {overlaps or 'none'}, outside figure: {outside or 'none'}")


def _save_fixed(fig, name):
    """Save without bbox cropping, so the PDF is exactly the drawn size."""
    check_text(fig, name)
    stem = os.path.join(FIG, name)
    fig.savefig(stem + ".pdf")
    if PREVIEW_DIR:
        fig.savefig(os.path.join(PREVIEW_DIR, name + ".png"), dpi=200)
    plt.close(fig)
    print("saved", stem + ".pdf")


# ---------------------------------------------------------------------------
# Fig. 4  single-agent cumulative reward, 3x3 grid (mean of seeds 42-44)
# ---------------------------------------------------------------------------
def single_cum_grid():
    order = ["AAPL", "COP", "CVX", "JPM", "MPC", "MSFT", "NVDA", "VLO", "XOM"]  # as before
    fig, axes = plt.subplots(3, 3, figsize=(4.8, 5.0), sharex=True)
    for idx, (ax, t, letter) in enumerate(zip(axes.flat, order, "abcdefghi")):
        cums = [pd.read_csv(os.path.join(OUT, f"single_eval_{t}_seed{s}.csv"))["reward"].cumsum().values
                for s in SEEDS]
        cum = np.mean(cums, axis=0)
        ax.plot(cum, color="black", lw=0.9)
        ax.axhline(0, color="black", lw=0.4, ls="--")
        ax.set_title(f"({letter}) {t}", loc="left", fontsize=8.5, pad=3)
        ax.tick_params(labelsize=7.5, length=2, pad=1.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlim(0, len(cum) - 1)
        ax.set_xticks([0, 100, 200])
        if idx >= 6:
            ax.set_xlabel("Test Day", fontsize=8.5)
        _clean(ax)
    fig.supylabel("Cumulative ESG-Adjusted Reward", fontsize=9, x=0.01)
    fig.tight_layout(rect=(0.03, 0, 1, 1), h_pad=0.8, w_pad=0.8)
    _save_fixed(fig, "cumulative_reward_grid_eval_v2")


# ---------------------------------------------------------------------------
# Fig. 7  investment rate by sector, random forest vs ESG DQN
# ---------------------------------------------------------------------------
def sector_invest():
    m = pd.read_csv(os.path.join(OUT, "oil_comparison_metrics.csv"))
    piv = m.pivot_table(index=["sector", "ticker"], columns="model", values="invest_rate")
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.6), sharey=True,
                             gridspec_kw={"width_ratios": [5, 3]})
    styles = [("Random Forest", "Random forest", dict(facecolor="0.60", edgecolor="black")),
              ("ESG DQN", "ESG DQN", dict(facecolor="white", edgecolor="black", hatch="////"))]
    w = 0.36
    for ax, sector, xlabel in [(axes[0], "Oil", "Oil and refining"),
                               (axes[1], "Tech", "Technology")]:
        p = piv.loc[sector]
        x = np.arange(len(p))
        for i, (col, lab, st) in enumerate(styles):
            ax.bar(x + (i - 0.5) * w, p[col], w, label=lab, linewidth=0.6, **st)
        ax.set_xticks(x)
        ax.set_xticklabels(p.index)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=8)
        _clean(ax)
    axes[0].set_ylabel("Investment Rate", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    _save_fixed(fig, "sector_invest_rate_v2")


FIGURES = {"fig1": architecture, "fig4": single_cum_grid, "fig5": marl_cumulative_panels,
           "fig6": oil_dqn_vs_rf, "fig7": sector_invest, "fig8": esg_vs_invest,
           "fig9": baselines_aapl, "figA1": training_grid}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGURES):
        FIGURES[name]()
