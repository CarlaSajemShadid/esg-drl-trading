"""
pilot_report.py
Turns outputs_pilot_v6/ (from pilot_experiments.py) into tables and figures.

  summary.csv          mean, sample SD, min, max over seeds (condition x ticker)
  paired_vs_ref.csv    each condition minus dqn_g99, matched by ticker and seed
  agreement.csv        share of test days on which two policies act the same
  random_baseline.csv  exposure-matched random timing, 1,000 permutations per
                       run, plus every circular shift of the action sequence
                       (keeps the length of invested and cash spells)
  costs.csv            test return after 0, 5, 10, 20 bp per position change
                       (starts in cash; closing the last position is not charged)
  tables.md            the same, readable
  fig_*.png

Usage:  python src/pilot_report.py
"""

import itertools
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
from config import RETURN_COL, load_dataset                      # noqa: E402
from pilot_experiments import CONDITIONS, OUT, SEEDS, TICKERS    # noqa: E402
from train import compute_metrics                                # noqa: E402

N_PERM, PERM_SEED = 1000, 2026
COSTS_BP = [0, 5, 10, 20]
METRICS = ["test_cumulative_return", "test_sharpe_ann", "test_mdd", "test_invest_rate",
           "test_turnover", "test_total_reward", "val_cumulative_return", "val_sharpe_ann"]
LABEL = {
    "dqn_g99": "DQN γ=0.99 (reference)", "dqn_g50": "DQN γ=0.50", "dqn_g0": "DQN γ=0",
    "bandit": "Linear bandit", "ridge": "Ridge regression", "mlp_reg": "Neural net regression",
    "E0_lam0": "E0: λ=0", "E2_const": "E2: all scores 0.5", "E2b_matched": "E2b: matched constant",
    "E3_perm1": "E3: permuted (1)", "E3_perm2": "E3: permuted (2)", "E3_perm3": "E3: permuted (3)",
    "E4_reversed": "E4: reversed 1−e", "M0_no_esg": "M0: no ESG at all",
    "M2_reward_only": "M2: ESG in reward only"}
TASK2 = ["dqn_g99", "dqn_g50", "dqn_g0", "bandit", "ridge", "mlp_reg"]
TASK3 = ["dqn_g99", "E0_lam0", "E2_const", "E2b_matched", "E3_perm1", "E3_perm2",
         "E3_perm3", "E4_reversed", "M0_no_esg", "M2_reward_only"]
growth = lambda x, axis=-1: np.prod(1.0 + x, axis=axis) - 1.0


def daily(c, t, s):
    d = pd.read_csv(os.path.join(OUT, "daily", f"{c}_{t}_seed{s}.csv"))
    return d[d["split"] == "test"].reset_index(drop=True)


def md(df):
    f = lambda v: "N/A" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    rows = [list(df.columns)] + [["---"] * df.shape[1]] + [[f(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def dot_figure(conds, runs, hold, title, path):
    """One panel per stock; one dot per seed, a tick at the mean."""
    fig, axes = plt.subplots(1, len(TICKERS), figsize=(10, 0.42 * len(conds) + 1.6), sharey=True)
    y = np.arange(len(conds))[::-1]
    for ax, t in zip(axes, TICKERS):
        for yi, c in zip(y, conds):
            v = runs[(runs["condition"] == c) & (runs["ticker"] == t)]["test_cumulative_return"].to_numpy() * 100
            ax.scatter(v, np.full(len(v), yi), s=46, color="#257de0", edgecolor="white", linewidth=1.2, zorder=3)
            ax.plot([v.mean()] * 2, [yi - 0.28, yi + 0.28], color="#191919", lw=2, zorder=2)
        ax.axvline(hold[t] * 100, color="#898781", lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.set_title(f"{t}   (buy and hold {hold[t] * 100:+.0f}%)", fontsize=10, loc="left", color="#191919")
        ax.set_yticks(y, [LABEL[c] for c in conds])
        ax.set_xlabel("2024 return, %", color="#666666")
        ax.grid(axis="x", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors="#666666")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color="#191919")
    fig.text(0.01, 0.01, "Dot = one seed (dots can overlap). Black tick = mean. Dashed line = buy and hold.",
             fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    runs = pd.read_csv(os.path.join(OUT, "all_runs.csv"))
    n_expected = len(CONDITIONS) * len(TICKERS) * len(SEEDS)
    assert len(runs) == n_expected, f"{len(runs)} runs, expected {n_expected}"
    runs["condition"] = pd.Categorical(runs["condition"], list(CONDITIONS), ordered=True)
    data = load_dataset()
    test = data[data["date"].dt.year == 2024]
    hold = {t: float(growth(test[test["ticker"] == t][RETURN_COL].to_numpy())) for t in TICKERS}
    save = lambda df, name: df.to_csv(os.path.join(OUT, name), index=False, lineterminator="\n")
    parts = ["# Pilot tables (AAPL, JPM, XOM; seeds 42-44; 2024 test year, exploratory)\n"]

    # Buy and hold, for reference
    bh = []
    for t in TICKERS:
        g = test[test["ticker"] == t]
        m = compute_metrics([dict(action=1, reward=0.0, esg_score=e, fin_return=r)
                             for e, r in zip(g["esg_score"], g[RETURN_COL])], 0.0)
        bh.append({"ticker": t, "return": m["cumulative_return"], "sharpe": m["sharpe_ann"], "mdd": m["mdd"]})
    parts += ["## Buy and hold, 2024\n", md(pd.DataFrame(bh)), ""]

    # Summary over seeds
    g = runs.groupby(["condition", "ticker"], observed=True)[METRICS]
    s = pd.concat({"mean": g.mean(), "sd": g.std(ddof=1), "min": g.min(), "max": g.max()}, axis=1)
    s.columns = [f"{m}_{k}" for k, m in s.columns]
    s = s.reset_index()
    save(s, "summary.csv")
    show = pd.DataFrame({
        "condition": s["condition"].map(LABEL).astype(str), "ticker": s["ticker"],
        **{n: [f"{a:.3f} ± {b:.3f}" for a, b in zip(s[f"test_{m}_mean"], s[f"test_{m}_sd"])]
           for n, m in [("return", "cumulative_return"), ("Sharpe (ann.)", "sharpe_ann"), ("MDD", "mdd"),
                        ("invested", "invest_rate"), ("turnover", "turnover"), ("shaped reward", "total_reward")]}})
    parts += ["## Test results, mean ± SD over seeds\n", md(show), ""]

    # Every run
    e = runs[["condition", "ticker", "seed", "test_cumulative_return", "test_sharpe_ann", "test_mdd",
              "test_invest_rate", "test_avg_esg_invested", "test_turnover"]]
    parts += ["## Every run\n", md(e.astype({"condition": str})), ""]

    # Paired differences against the reference
    ref = runs[runs["condition"] == "dqn_g99"].set_index(["ticker", "seed"])
    rows = []
    for c in list(CONDITIONS)[1:]:
        x = runs[runs["condition"] == c].set_index(["ticker", "seed"]).loc[ref.index]
        for m in ("test_cumulative_return", "test_sharpe_ann", "test_invest_rate", "test_total_reward"):
            d = (x[m] - ref[m]).dropna()
            for t in TICKERS + ["ALL"]:
                v = d if t == "ALL" else d[d.index.get_level_values("ticker") == t]
                rows.append({"condition": c, "ticker": t, "metric": m, "n": len(v), "mean_diff": v.mean(),
                             "sd_diff": v.std(ddof=1), "min": v.min(), "max": v.max(),
                             "higher": int((v > 0).sum()), "lower": int((v < 0).sum())})
    p = pd.DataFrame(rows)
    save(p, "paired_vs_ref.csv")
    q = p[p["ticker"] == "ALL"].drop(columns=["ticker"])
    parts += ["## Paired differences: condition minus DQN γ=0.99 (9 matched runs)\n", md(q), ""]

    # Does changing the model change behaviour more than changing the seed?
    act = {(c, t, s): daily(c, t, s)["action"].to_numpy() for c in CONDITIONS for t in TICKERS for s in SEEDS}
    rows = []
    for t in TICKERS:
        for c in CONDITIONS:
            rows.append({"ticker": t, "comparison": "other seed, same model", "condition": c,
                         "agreement": np.mean([(act[c, t, a] == act[c, t, b]).mean()
                                               for a, b in itertools.combinations(SEEDS, 2)])})
            if c != "dqn_g99":
                rows.append({"ticker": t, "comparison": "vs dqn_g99, same seed", "condition": c,
                             "agreement": np.mean([(act[c, t, s] == act["dqn_g99", t, s]).mean() for s in SEEDS])})
    a = pd.DataFrame(rows)
    save(a, "agreement.csv")
    pv = a.pivot_table(index="condition", columns="comparison", values="agreement", sort=False).reset_index()
    parts += ["## Share of test days with the same action (mean over stocks)\n", md(pv), ""]

    # Exposure-matched random timing, and trading costs
    rows, cost = [], []
    for c in CONDITIONS:
        for t in TICKERS:
            for s in SEEDS:
                d = daily(c, t, s)
                x, r = d["action"].to_numpy(), d["fin_return"].to_numpy()
                got = growth(x * r)
                rng = np.random.default_rng(PERM_SEED)
                perm = growth(rng.permuted(np.tile(x, (N_PERM, 1)), axis=1) * r)
                shift = growth(x[(np.arange(len(x)) - np.arange(1, len(x))[:, None]) % len(x)] * r)
                fixed = x.min() == x.max()        # always in or always out: no timing to test
                tol = 1e-12
                rows.append({"condition": c, "ticker": t, "seed": s, "invested": x.mean(), "return": got,
                             "random_mean": perm.mean(), "random_p05": np.quantile(perm, .05),
                             "random_p95": np.quantile(perm, .95),
                             "p_perm": np.nan if fixed else (1 + (perm >= got - tol).sum()) / (N_PERM + 1),
                             "p_shift": np.nan if fixed else (1 + (shift >= got - tol).sum()) / (len(shift) + 1)})
                move = np.abs(np.diff(np.concatenate([[0], x])))
                cost.append({"condition": c, "ticker": t, "seed": s, "turnover": int(move.sum()),
                             **{f"return_{k}bp": growth(x * r - k / 1e4 * move) for k in COSTS_BP}})
    b, k = pd.DataFrame(rows), pd.DataFrame(cost)
    save(b, "random_baseline.csv")
    save(k, "costs.csv")
    z = b.groupby("condition", sort=False).agg(
        runs_tested=("p_perm", "count"), median_p=("p_perm", "median"), min_p=("p_perm", "min"),
        below_005=("p_perm", lambda v: int((v < .05).sum())),
        shift_below_005=("p_shift", lambda v: int((v < .05).sum()))).reset_index()
    parts += ["## Exposure-matched random timing (tail fraction; small = better than luck)\n", md(z), ""]
    z = k.groupby("condition", sort=False)[["turnover"] + [f"return_{x}bp" for x in COSTS_BP]].mean().reset_index()
    parts += ["## Test return after trading costs (mean of 9 runs)\n", md(z), ""]

    with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts))
    dot_figure(TASK2, runs, hold, "Decision horizon and simpler models", os.path.join(OUT, "fig_horizon.png"))
    dot_figure(TASK3, runs, hold, "ESG controls", os.path.join(OUT, "fig_esg_controls.png"))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
