"""
buy_and_hold_comparison.py
Compare each model's 2024 cumulative return with buy-and-hold on the same stock.

Buy-and-hold (bh_return) compounds every 2024 test-day daily_return, i.e. it is
what an agent that invests on all 251 test days would score under the same
accounting as train.compute_metrics (cumulative return = prod(1 + r) - 1 over
invest days, stay-out days = 0). It equals close(2024-12-30) / close(last 2023
day) - 1. bh_return_close_to_close is the literal "buy at the first test day's
close, sell at the last" figure, which leaves out the first day's return.

Agent returns come from the saved v5 eval files: single-agent ESG DQN and MARL
DQN are means over seeds 42-44 (as in the paper); random forest is one run.
There is no random forest run for JPM, so those cells are empty.

Output: data/buy_and_hold_comparison.csv (one row per ticker x model).
Run from the project root:  python src/buy_and_hold_comparison.py
"""

import os
import pandas as pd

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA     = os.path.join(ROOT, "data", "merged_dataset.csv")
OUTPUTS  = os.path.join(ROOT, "outputs_v5")
OUT_CSV  = os.path.join(ROOT, "data", "buy_and_hold_comparison.csv")

TEST_YEAR = 2024
SEEDS     = [42, 43, 44]
TICKERS   = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "CVX", "COP", "MPC", "VLO"]
SECTOR    = {"AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "JPM": "Finance",
             "XOM": "Oil", "CVX": "Oil", "COP": "Oil",
             "MPC": "Refining", "VLO": "Refining"}
MODELS    = {  # model name -> eval file pattern ({t}=ticker, {s}=seed)
    "ESG DQN (single)": ("single_eval_{t}_seed{s}.csv", SEEDS),
    "MARL DQN":         ("marl_eval_{t}_seed{s}.csv",   SEEDS),
    "Random forest":    ("rf_eval_{t}.csv",             [None]),
}


def cum_return(eval_df):
    """Same formula as train.compute_metrics: stay-out days earn 0."""
    r = eval_df["fin_return"].where(eval_df["action"] == 1, 0.0)
    return float((1.0 + r).prod() - 1.0)


def main():
    df = pd.read_csv(DATA, parse_dates=["date"])
    test = df[df["date"].dt.year == TEST_YEAR].sort_values(["ticker", "date"])

    rows = []
    for t in TICKERS:
        g = test[test["ticker"] == t]
        bh = float((1.0 + g["daily_return"]).prod() - 1.0)
        bh_cc = float(g["close"].iloc[-1] / g["close"].iloc[0] - 1.0)

        for model, (pattern, seeds) in MODELS.items():
            per_seed = []
            for s in seeds:
                path = os.path.join(OUTPUTS, pattern.format(t=t, s=s))
                if not os.path.exists(path):
                    continue
                ev = pd.read_csv(path, parse_dates=["date"])
                # eval rows must line up with the 2024 test days
                assert len(ev) == len(g) and (ev["date"].values == g["date"].values).all(), path
                per_seed.append(cum_return(ev))

            row = {"ticker": t, "sector": SECTOR[t], "model": model,
                   "bh_return": round(bh, 4),
                   "bh_return_close_to_close": round(bh_cc, 4)}
            if per_seed:
                agent = sum(per_seed) / len(per_seed)
                row.update({
                    "n_runs":            len(per_seed),
                    "agent_cum_return":  round(agent, 4),
                    "profitable":        agent > 0,
                    "profitable_runs":   f"{sum(r > 0 for r in per_seed)}/{len(per_seed)}",
                    "excess_vs_bh":      round(agent - bh, 4),
                    "beat_bh":           agent > bh,
                })
            else:
                row.update({"n_runs": 0, "agent_cum_return": None, "profitable": None,
                            "profitable_runs": None, "excess_vs_bh": None, "beat_bh": None})
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    # ---- printed table -------------------------------------------------
    def pct(x):
        return "   n/a" if pd.isna(x) else f"{x*100:+6.1f}%"

    print(f"Buy-and-hold vs agents, {TEST_YEAR} test year (cumulative return)\n")
    hdr = f"{'Ticker':<6} {'Model':<17} {'B&H':>7} {'Agent':>7} {'Profit?':<11} {'vs B&H':>8}  Result"
    print(hdr); print("-" * len(hdr) + "-" * 8)
    for t in TICKERS:
        for _, r in out[out["ticker"] == t].iterrows():
            if r["n_runs"] == 0:
                print(f"{t:<6} {r['model']:<17} {pct(r['bh_return'])} {'   n/a':>7} {'no run':<11} {'n/a':>8}")
                continue
            prof = ("yes" if r["profitable"] else "no") + f" ({r['profitable_runs']})"
            verdict = "gained" if r["beat_bh"] else "missed"
            print(f"{t:<6} {r['model']:<17} {pct(r['bh_return'])} {pct(r['agent_cum_return'])} "
                  f"{prof:<11} {r['excess_vs_bh']*100:+7.1f}pp  {verdict} {abs(r['excess_vs_bh'])*100:.1f}pp")
        print()

    print("Summary by model")
    for model in MODELS:
        m = out[(out["model"] == model) & (out["n_runs"] > 0)]
        print(f"  {model:<17} profitable on {int(m['profitable'].sum())}/{len(m)} stocks, "
              f"beat B&H on {int(m['beat_bh'].sum())}/{len(m)}, "
              f"mean excess vs B&H {m['excess_vs_bh'].mean()*100:+.1f}pp")
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
