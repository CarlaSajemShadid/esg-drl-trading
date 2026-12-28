# Pilot reproduction: single-agent ESG DQN, v1.0 configuration

- Generated: 2026-12-28 12:35
- Code: `v1.0-nov27-paper-7-g6ec1e46` on branch `data-integrity`
- Saved results: `outputs_v5/` (tag `v1.0-nov27-paper`)
- New results: `outputs_repro_pilot/`
- Data: `data/merged_dataset.csv`, same content as v1.0 (line endings aside); lambda = 0.05

Verdicts: **EXACT** = every action and metric identical (within 1e-4); **CLOSE** = at least 95% of actions agree and metrics within 0.01; **DIFFERENT** = anything else.

| Ticker | Seed | Verdict | Action agreement | Cum. return new / saved | Sharpe-like new / saved | Invest rate new / saved |
|---|---|---|---|---|---|---|
| AAPL | 42 | EXACT | 100.0% | 0.3952 / 0.3952 | 0.1020 / 0.1020 | 0.9363 / 0.9363 |
| AAPL | 43 | EXACT | 100.0% | 0.2896 / 0.2896 | 0.1155 / 0.1155 | 0.4502 / 0.4502 |
| AAPL | 44 | EXACT | 100.0% | 0.1245 / 0.1245 | 0.0706 / 0.0706 | 0.3227 / 0.3227 |
| JPM | 42 | EXACT | 100.0% | 0.3451 / 0.3451 | 0.0876 / 0.0876 | 0.9721 / 0.9721 |
| JPM | 43 | EXACT | 100.0% | 0.4284 / 0.4284 | 0.1032 / 0.1032 | 0.9960 / 0.9960 |
| JPM | 44 | EXACT | 100.0% | -0.0083 / -0.0083 | -0.0051 / -0.0051 | 0.0996 / 0.0996 |
| XOM | 42 | EXACT | 100.0% | 0.0785 / 0.0785 | 0.0310 / 0.0310 | 0.9960 / 0.9960 |
| XOM | 43 | EXACT | 100.0% | 0.0858 / 0.0858 | 0.0349 / 0.0349 | 0.8446 / 0.8446 |
| XOM | 44 | EXACT | 100.0% | -0.0005 / -0.0005 | 0.0021 / 0.0021 | 0.1235 / 0.1235 |

**Summary:** 9 EXACT

Full per-metric values: `comparison_by_seed.csv`. Packages and data checksums: `run_manifest.json`.
