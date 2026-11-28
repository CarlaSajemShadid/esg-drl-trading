# ESG-Aware Deep Reinforcement Learning for Equity Trading

Code, data, and results for the paper *ESG-Aware Deep Reinforcement Learning for Equity Trading* (C. Seibert, Alabama A&M University).

Deep Q-Network (DQN) agents decide each trading day whether to invest in a stock or stay out. Their reward is the day's return minus an ESG penalty, λ(1 − ESG)σ. In the multi-agent (MARL) setting, each agent also pays a crowding penalty, βσ, for every other agent that invests on the same day. Nine U.S. stocks are traded: AAPL, MSFT, NVDA, JPM, XOM, CVX, COP, MPC, and VLO. Data through 2022 is used for training, 2023 for selecting λ, and 2024 is held out for testing.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | All code: data preparation, environments, DQN agent, training, baselines, ablations, analysis, figures |
| `run_all.py` | Runs the full pipeline from data download to figures |
| `data/esg_scores.csv` | Annual ESG scores (assigned by hand for this project) |
| `data/merged_dataset.csv` | Daily prices, features, and ESG scores used in every experiment |
| `selected_lambda.json` | λ chosen on the 2023 validation year (0.05) |
| `outputs_v5/` | Final results reported in the paper: per-day evaluation logs, metrics, trained models (`.pt`) |
| `figures_v5_lncs/` | Final figures (PDF and PNG) |
| `lncs_paper/` | LaTeX source of the paper (Springer LNCS format) |

## Setup

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run the whole pipeline (data, λ selection, single-agent and MARL training with seeds 42, 43, 44, baselines, ablations, figures):

```bash
python run_all.py
```

To resume from a given step, use `python run_all.py --start_from N`. You can also run the steps one at a time:

```bash
python src/prepare_data.py            # download prices, build data/merged_dataset.csv
python src/check_leak.py              # check that no feature uses same-day information
python src/ablation_lambda.py         # λ sweep on 2023, writes selected_lambda.json
python src/train.py --ticker AAPL     # single-agent DQN (repeat for each ticker)
python src/baselines.py               # logistic regression, random forest, MLP, non-ESG DQN
python src/compare_oil.py             # ESG DQN vs random forest by sector
python src/train_marl.py              # MARL DQN, all nine stocks
python src/ablation_beta.py           # β sweep
python src/compare_single_vs_marl.py  # single-agent vs MARL
```

Analysis scripts used for specific tables and figures in the paper:

| Script | Produces |
|---|---|
| `src/reward_decomposition.py` | Reward split into return, ESG penalty, and crowding penalty |
| `src/buy_and_hold_comparison.py` | Buy-and-hold comparison (`data/buy_and_hold_comparison.csv`) |
| `src/invest_vs_out_features.py` | Volatility and momentum on invest vs stay-out days (`data/invest_vs_out_features.csv`, table in the paper) |
| `src/make_lncs_figures.py` | Figures 2, 3, 10-12 |
| `src/make_lncs_paper_figures.py` | Figures 1, 4-9 and A1, drawn at printed size and checked for overlapping or undersized text (`python src/make_lncs_paper_figures.py fig6 fig8` redraws only the named ones) |
| `src/make_lncs_appendix_tables.py` | Appendix B and C tables (`lncs_paper/appendix_data.tex`) |

Prices are downloaded from Yahoo Finance with `yfinance`. Yahoo revises adjusted prices from time to time, so a fresh download can differ slightly from `data/merged_dataset.csv`. Use the included file to reproduce the paper's numbers exactly.

## Building the paper

Upload the `lncs_paper/` folder to Overleaf (pdfLaTeX), or compile locally with `pdflatex` + `bibtex`.

## Notes and limitations

- ESG scores are hand-assigned and annual, so this is a proof of concept, not an investment strategy.
- No transaction costs are modeled.
- An earlier version of the pipeline had a look-ahead leak. It was fixed, and every result here comes from the corrected pipeline (`src/check_leak.py` verifies this).
