"""
make_lncs_appendix_tables.py
Write lncs_paper/appendix_data.tex: Appendix B (dataset) and Appendix C
(per-seed test results), with every number read from the saved files.

  data/merged_dataset.csv              prices, returns, features, ESG in effect
  outputs_v5/single_vs_marl_metrics.csv per-seed 2024 metrics (single + MARL)

Run from the project root:  python src/make_lncs_appendix_tables.py
"""

import os
import pandas as pd

BASE    = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
DATA    = os.path.join(BASE, "data", "merged_dataset.csv")
METRICS = os.path.join(BASE, "outputs_v5", "single_vs_marl_metrics.csv")
OUT     = os.path.join(BASE, "lncs_paper", "appendix_data.tex")

TICKERS = ["MSFT", "AAPL", "NVDA", "JPM", "CVX", "XOM", "COP", "MPC", "VLO"]
SECTOR  = {"MSFT": "Technology", "AAPL": "Technology", "NVDA": "Technology",
           "JPM": "Finance", "CVX": "Oil", "XOM": "Oil", "COP": "Oil",
           "MPC": "Refining", "VLO": "Refining"}
SEEDS   = [42, 43, 44]


def num(x, fmt="{:.3f}"):
    """Format a number with a proper minus sign for LaTeX."""
    s = fmt.format(x)
    return s.replace("-", "$-$") if s.startswith("-") else s


def split_of(year):
    return "train" if year <= 2022 else ("val" if year == 2023 else "test")


def main():
    d = pd.read_csv(DATA, parse_dates=["date"])
    d["year"] = d["date"].dt.year
    d["split"] = d["year"].map(split_of)
    L = []

    # ------------------------------------------------------------------ B
    L += [r"\section*{Appendix B. Dataset}",
          r"\addcontentsline{toc}{section}{Appendix B. Dataset}",
          r"\setcounter{table}{0}",
          r"\renewcommand{\thetable}{B\arabic{table}}",
          r"\renewcommand{\theHtable}{B\arabic{table}}",
          ""]
    n_rows = len(d)
    L += [
        "This appendix describes the data used in every experiment. All of it is held in one "
        "file, built by the data-preparation script from daily Yahoo Finance prices "
        "(split- and dividend-adjusted closing price and volume) and the hand-assigned annual "
        f"ESG scores. It covers {d['ticker'].nunique()} stocks and {n_rows:,} stock-days "
        f"from {d['date'].min():%d %B %Y} to {d['date'].max():%d %B %Y}. The first weeks of "
        "2020 are used only to fill the 20-day feature windows. Every stock has the same "
        "trading days, so Table~\\ref{tab:split} applies to each of them.",
        ""]

    # B1 split
    L += [r"\begin{table}[!htbp]", r"\centering",
          r"\caption{Data split. Trading days are per stock.}", r"\label{tab:split}",
          r"\begin{tabular}{llllr}", r"\toprule",
          r"Split & Use & First day & Last day & Trading days \\", r"\midrule"]
    use = {"train": "Training", "val": r"Validation ($\lambda$ selection only)", "test": "Test"}
    label = {"train": "Train", "val": "Validation", "test": "Test"}
    one = d[d["ticker"] == "AAPL"]
    for sp in ["train", "val", "test"]:
        g = one[one["split"] == sp]
        L.append(f"{label[sp]} & {use[sp]} & {g['date'].min():%Y-%m-%d} & "
                 f"{g['date'].max():%Y-%m-%d} & {len(g)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # B2 features
    L += [r"\begin{table}[!htbp]", r"\centering",
          r"\caption{State features. The five market features are lagged one day, so the "
          r"agent only sees information from before the day it decides on. All six are "
          r"standard-scaled with statistics fit on the training split.}",
          r"\label{tab:features}", r"\small",
          r"\begin{tabular}{p{0.32\textwidth}p{0.6\textwidth}}", r"\toprule",
          r"Feature & Definition \\", r"\midrule",
          r"Previous day's return & $R_{t-1} = P_{t-1}/P_{t-2} - 1$, with $P$ the adjusted close \\",
          r"20-day volatility & Standard deviation of the last 20 daily returns, ending on day $t-1$ \\",
          r"Volume z-score & Day $t-1$ volume minus its 20-day mean, divided by its 20-day standard deviation \\",
          r"5-day momentum & $P_{t-1}/P_{t-6} - 1$ \\",
          r"20-day momentum & $P_{t-1}/P_{t-21} - 1$ \\",
          r"ESG score & Annual score in effect on day $t$ (Table~\ref{tab:esg}) \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # B3 ESG by year
    years = sorted(d["year"].unique())
    # score in effect for (almost) the whole year; a new score starts on the
    # 31 December it is recorded, which is a trading day only in 2021
    esg = d.groupby(["ticker", "year"])["esg_score"].agg(lambda s: s.mode().iloc[0]).to_frame("min")
    n_switch = (d.groupby(["ticker", "year"])["esg_score"].nunique() > 1).sum()
    L += ["Each ESG score is recorded on 31 December and applies from that date until the "
          "next one, so each calendar year mostly uses the score recorded at the end of the "
          "previous year (Table~\\ref{tab:esg}). The 2020 rows use the earliest score on file. "
          "31 December 2021 was a trading day, so on that one day the 2022 score is already "
          f"in use ({n_switch} stock-days in total).", ""]
    L += [r"\begin{table}[!htbp]", r"\centering",
          r"\caption{ESG score in effect in each calendar year. A score of 0.60 or higher "
          r"counts as ESG compliant.}", r"\label{tab:esg}",
          r"\begin{tabular}{ll" + "c" * len(years) + "}", r"\toprule",
          "Ticker & Sector & " + " & ".join(str(y) for y in years) + r" \\", r"\midrule"]
    for t in TICKERS:
        L.append(f"{t} & {SECTOR[t]} & " +
                 " & ".join(f"{esg.loc[(t, y), 'min']:.2f}" for y in years) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # B4 return statistics
    L += [r"\begin{table}[!htbp]", r"\centering",
          r"\caption{Daily return statistics in percent (mean and standard deviation) for each "
          r"split. The training standard deviation is $\sigma_i$, which scales the ESG and "
          r"crowding penalties. The last column is the 2024 buy-and-hold return.}",
          r"\label{tab:returns}", r"\small", r"\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{lrrrrrrr}", r"\toprule",
          r" & \multicolumn{2}{c}{Train} & \multicolumn{2}{c}{Validation} & "
          r"\multicolumn{2}{c}{Test} & \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
          r"Ticker & Mean & SD ($\sigma_i$) & Mean & SD & Mean & SD & Buy-and-hold \\",
          r"\midrule"]
    for t in TICKERS:
        g = d[d["ticker"] == t]
        cells = []
        for sp in ["train", "val", "test"]:
            r = g[g["split"] == sp]["daily_return"]
            cells += [num(100 * r.mean(), "{:.3f}"), num(100 * r.std(), "{:.2f}")]
        test = g[g["split"] == "test"]["daily_return"]
        bh = 100 * ((1 + test).prod() - 1)
        bh_s = f"+{bh:.1f}" if bh >= 0 else num(bh, "{:.1f}")
        L.append(f"{t} & " + " & ".join(cells) + f" & {bh_s}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ------------------------------------------------------------------ C
    m = pd.read_csv(METRICS)
    L += [r"\FloatBarrier",
          r"\section*{Appendix C. Per-Seed Test Results}",
          r"\addcontentsline{toc}{section}{Appendix C. Per-Seed Test Results}",
          r"\setcounter{table}{0}",
          r"\renewcommand{\thetable}{C\arabic{table}}",
          r"\renewcommand{\theHtable}{C\arabic{table}}",
          "",
          "The results in Section~4 are means over seeds 42, 43, and 44. "
          "Tables~\\ref{tab:seed-single} and~\\ref{tab:seed-marl} give each seed's 2024 "
          "test result, which shows how much the runs vary.",
          ""]
    for model, lab, cap in [
            ("Single-Agent DQN", "tab:seed-single", r"Single-agent ESG DQN ($\lambda = 0.05$), 2024 test year, by seed."),
            ("MARL DQN", "tab:seed-marl", r"MARL DQN ($\lambda = 0.05$, $\beta = 0.05$), 2024 test year, by seed.")]:
        mm = m[m["model"] == model].set_index(["ticker", "seed"])
        L += [r"\begin{table}[!htbp]", r"\centering", f"\\caption{{{cap}}}", f"\\label{{{lab}}}",
              r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
              r"\begin{tabular}{l" + "r" * 9 + "}", r"\toprule",
              r" & \multicolumn{3}{c}{Total reward} & \multicolumn{3}{c}{Cum. return} & "
              r"\multicolumn{3}{c}{Invest rate} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
              "Ticker" + (" & 42 & 43 & 44" * 3) + r" \\", r"\midrule"]
        for t in TICKERS:
            row = [num(mm.loc[(t, s), "total_reward"]) for s in SEEDS]
            row += [num(mm.loc[(t, s), "cumulative_return"]) for s in SEEDS]
            row += [f"{mm.loc[(t, s), 'invest_rate']:.2f}" for s in SEEDS]
            L.append(f"{t} & " + " & ".join(row) + r" \\")
        L += [r"\midrule"]
        tot = [num(mm.xs(s, level="seed")["total_reward"].sum()) for s in SEEDS]
        L.append(r"All 9 (sum) & " + " & ".join(tot) + r" & & & & & & \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("% Generated by src/make_lncs_appendix_tables.py -- do not edit by hand.\n")
        f.write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
