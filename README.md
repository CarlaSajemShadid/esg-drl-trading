# ESG-Aware Deep Reinforcement Learning for Equity Trading

Code, data, and results for the paper *ESG-Aware Deep Reinforcement Learning for Equity Trading* (C. Seibert, Alabama A&M University).

Deep Q-Network (DQN) agents decide each trading day whether to invest in a stock or stay out. Their reward is the day's return minus an ESG penalty, λ(1 − ESG)σ. In the multi-agent (MARL) setting, each agent also pays a crowding penalty, βσ, for every other agent that invests on the same day. Nine U.S. stocks are traded: AAPL, MSFT, NVDA, JPM, XOM, CVX, COP, MPC, and VLO. Data through 2022 is used for training, 2023 for selecting λ, and 2024 is held out for testing.

## Status of this branch

The paper reports the **v1.0** results (tag `v1.0-nov27-paper`). This branch, `data-integrity`, corrects the data pipeline and prepares a full rerun (**v6**). The v1.0 data, results and figures are kept unchanged next to the new ones.

| | v1.0 (paper) | v6 (this branch) |
|---|---|---|
| Trade timing | Filled at the same close the features come from | Filled at the next open, held to the following open |
| ESG scores | First score back-filled over all of 2020 | Used only after their date, so 2020 is dropped |
| Training period | Feb 2020 to Dec 2022 | 2021 to 2022 |
| If prices cannot be downloaded | Could fall back to synthetic data | Stops with an error |
| λ selection on 2023 | Seed 42 | Mean of seeds 42, 43, 44 |
| Dataset | `data/merged_dataset.csv` | `data/merged_dataset_v6.csv` |
| λ file | `selected_lambda.json` | `selected_lambda_v6.json` |
| Results | `outputs_v5/`, `figures_v5_lncs/` | `outputs_pilot_v6/` (three-stock pilot, done) and `outputs_v6/`, `figures_v6/` (λ selection only; nine-stock and MARL retraining not run yet) |

Numbers in the paper should not be compared directly with v6 numbers: the trade timing and the training period both differ.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | All code: data preparation, environments, DQN agent, training, baselines, ablations, analysis, figures |
| `run_all.py` | Runs the full pipeline from data download to figures |
| `data/esg_scores.csv` | Annual ESG scores (assigned by hand for this project) |
| `data/merged_dataset.csv` | v1.0 dataset: daily prices, features, and ESG scores behind the paper |
| `data/merged_dataset_v6.csv` | Corrected dataset with the next-open `trade_return` column |
| `data/prices_raw_v6.csv` | Raw prices the v6 features are built from |
| `data/data_provenance_v6.json` | Source, download time, settings, and SHA-256 checksums for v6 |
| `selected_lambda.json` | v1.0 λ, chosen on the 2023 validation year (0.05) |
| `tests/` | Hand-calculated checks of rewards, the last trading day, metrics, and the leak checks |
| `outputs_repro_pilot/` | Reproduction of the v1.0 single-agent results (AAPL, JPM, XOM) |
| `outputs_pilot_v6/` | Pilot on the corrected data: findings (`README.md`), tables, daily decisions, figures |
| `outputs_v5/` | v1.0 results reported in the paper: per-day evaluation logs, metrics, trained models (`.pt`) |
| `figures_v5_lncs/` | v1.0 figures (PDF and PNG) |
| `lncs_paper/` | LaTeX source of the paper (Springer LNCS format) |

## Setup

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

## Checks

```bash
python -m unittest discover tests     # hand-calculated tests
python src/check_leak.py              # rebuilds every feature, ESG score and trade return from raw prices
```

## Reproducing the paper (v1.0)

```bash
python src/reproduce_pilot.py
```

This retrains the single-agent DQN on AAPL, JPM, and XOM with seeds 42, 43, and 44 on the v1.0 data and compares every decision with `outputs_v5/`. All nine runs matched exactly (`outputs_repro_pilot/comparison_report.md`). To run any other script on the v1.0 data, set the environment variable `ESG_DATA_VERSION=v1` and give it its own `--out_dir`, so that `outputs_v5/` is not overwritten.

## Running the corrected pipeline (v6)

Run the whole pipeline (data, λ selection, single-agent and MARL training with seeds 42, 43, 44, baselines, ablations, figures):

```bash
python run_all.py
```

Results go to `outputs_v6/`, with a `run_manifest.json` recording the commit, package versions, data checksums, and run times. Add `--jobs 9` to run independent steps in parallel, or `--start_from N` and `--stop_after N` to run part of it. You can also run the steps one at a time:

```bash
python src/prepare_data.py            # download prices, build data/merged_dataset_v6.csv
python src/check_leak.py              # check that nothing uses information from the future
python src/ablation_lambda.py         # λ sweep on 2023, writes selected_lambda_v6.json
python src/train.py --ticker AAPL     # single-agent DQN (repeat for each ticker)
python src/baselines.py               # logistic regression, random forest, MLP, non-ESG DQN
python src/compare_oil.py             # ESG DQN vs random forest by sector
python src/train_marl.py              # MARL DQN, all nine stocks
python src/ablation_beta.py           # β sweep
python src/compare_single_vs_marl.py  # single-agent vs MARL
```

`prepare_data.py --execution next_close` fills trades at the close instead, and `--esg-lag-days N` delays when each ESG score becomes usable.

Pilot experiments on AAPL, JPM, and XOM (run after λ selection):

| Script | Does |
|---|---|
| `src/pilot_experiments.py` | Compares discount factors (γ = 0, 0.5, 0.99), a contextual bandit and regression baselines, and tests constant, permuted, reversed, and removed ESG scores |
| `src/pilot_report.py` | Seed summaries, paired differences, random-timing and trading-cost checks, figures |

Analysis scripts used for specific tables and figures in the paper:

| Script | Produces |
|---|---|
| `src/reward_decomposition.py` | Reward split into return, ESG penalty, and crowding penalty |
| `src/buy_and_hold_comparison.py` | Buy-and-hold comparison (`data/buy_and_hold_comparison.csv`) |
| `src/invest_vs_out_features.py` | Volatility and momentum on invest vs stay-out days (`data/invest_vs_out_features.csv`, table in the paper) |
| `src/make_lncs_figures.py` | Figures 2, 3, 10-12 |
| `src/make_lncs_paper_figures.py` | Figures 1, 4-9 and A1, drawn at printed size and checked for overlapping or undersized text (`python src/make_lncs_paper_figures.py fig6 fig8` redraws only the named ones) |
| `src/make_lncs_appendix_tables.py` | Appendix B and C tables (`lncs_paper/appendix_data.tex`) |

Prices are downloaded from Yahoo Finance with `yfinance`. Yahoo revises adjusted prices from time to time, so a fresh download can differ slightly from the saved files. Use the included files to reproduce the numbers exactly.

## Building the paper

Upload the `lncs_paper/` folder to Overleaf (pdfLaTeX), or compile locally with `pdflatex` + `bibtex`.

## Notes and limitations

- ESG scores are hand-assigned and annual, so this is a proof of concept, not an investment strategy.
- Training does not include transaction costs. The pilot report applies 5, 10, and 20 basis points per position change afterward.
- 2024 results have already been used to make research decisions, so new results on 2024 are exploratory, not a fresh test.
- Known issues in v1.0: ESG scores for 2020 were back-filled from the 2020 year-end score, and trades were assumed to fill at the same close used to decide them. Both are corrected in v6. An earlier look-ahead leak in the price features was fixed before v1.0.
