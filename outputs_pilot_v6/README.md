# Pilot results on the corrected data (v6)

AAPL, JPM, XOM; seeds 42, 43, 44; 15 conditions; 135 runs, all completed. Trained on 2021-2022, λ chosen on 2023, tested on 2024. Trades fill at the next open. 2024 was already used in earlier work, so these results are exploratory. Three seeds measure training randomness only, not market uncertainty.

Full tables: `tables.md`. Every run: `all_runs.csv`. Daily decisions: `daily/`. Settings and checksums: `run_manifest.json`.

## Findings

**1. λ is not well determined by the 2023 data.** The rule selected λ = 1.0 (v1.0 selected 0.05). Its advantage over 0.05 in mean daily Sharpe is 0.007 with a standard error of 0.013 across nine stocks, and the best λ differs by stock, from 0.05 to 2.0.

**2. At λ = 1.0 the best simple rule is to stay out, and the DQN does not find it.** The average daily penalty in training (0.56% AAPL, 0.65% JPM, 1.37% XOM) is far above the average daily return (0.02%, 0.04%, 0.24%). Ridge regression never invests, and the linear bandit almost never does; both score about 0. The DQN with γ = 0.99 invests on 39% of test days and has a negative shaped reward in all 9 runs (mean −0.46). Across all DQN variants, 8 of 108 runs have a positive one.

**3. The DQN overfits.** Its average shaped reward per episode at the end of training is +1.6 to +1.8, against −0.43 to −0.46 on 2024.

**4. No reliable difference between discount factors.**

| | γ = 0 | γ = 0.50 | γ = 0.99 |
|---|---|---|---|
| 2024 return, mean of 9 runs | 8.6% | 8.4% | 17.6% |
| Shaped reward, mean of 9 runs | −0.43 | −0.46 | −0.46 |

γ = 0.99 minus γ = 0 is +9.1 percentage points of return, but the SD of the matched differences is 26 points and most of the gap comes from JPM, where γ = 0.99 was invested 83% of the time in a year the stock rose 45%. Changing the seed changes the decisions about as much as changing γ: two γ = 0.99 runs with different seeds agree on 71% of days, and two γ = 0 runs on 50%. This gives no evidence that sequential learning is needed. It does not prove the methods are equal.

**5. No detectable effect of ESG information.** Constant, permuted, reversed and removed scores all give returns within about 10 percentage points of the original scores on average, with matched-difference SDs of 16 to 33 points and no consistent direction. A stock's score is also constant through 2024, so these single-stock agents cannot show ESG selection. In addition, the 2024 score is 4 to 5 training standard deviations above anything seen in training, so the network has to extrapolate on that input.

**6. Little evidence of timing skill.** Against 1,000 random reorderings with the same number of invested days, 11 of 115 testable runs have a tail fraction below 0.05, where about 6 would be expected by chance. The runs are not independent. For the reference DQN it is 1 of 9.

**7. Buy and hold is hard to beat.** 2024 buy-and-hold returns were 35.5% (AAPL), 45.4% (JPM) and 8.8% (XOM). DQN variants beat them in 5, 2 and 16 of 36 runs. Trading costs of 20 basis points per position change cut the reference DQN's mean return from 17.6% to 9.3%.

## Notes on the methods

- With this code, DQN at γ = 0 is itself a neural contextual bandit with replay. The separate linear bandit is a simpler version without replay.
- Ridge regression and the linear bandit gain little from the seeds: ridge is identical for all three.
- E0 is also condition M1, and the reference (DQN γ = 0.99) is also E1 and M3.
- Because λ was selected close to arbitrarily, findings 2 and 5 should be repeated at λ = 0.05 before drawing conclusions.
