"""
reward_decomposition.py
Split test-set total reward into its parts, using only saved eval CSVs
(no training):

  MARL   : reward = return - ESG penalty - crowding penalty
  Single : reward = return - ESG penalty

  return           = sum of fin_return on invest days
  ESG penalty      = sum of lam * (1 - esg_score) * sigma on invest days
  crowding penalty = sum of beta * (invest_count - 1) * sigma on invest days

sigma is the per-ticker std of train-set daily_return, the same value the
environments use. The script checks that the parts add back up to the
logged reward.

Outputs (in --out_dir):
  reward_split_marl.csv          mean over seeds, per ticker + TOTAL
  reward_split_single.csv        mean over seeds, per ticker + TOTAL
  reward_split_by_seed.csv       every ticker x seed x model

Usage:
  python src/reward_decomposition.py --out_dir outputs_v5
  python src/reward_decomposition.py --out_dir outputs_v5 --marl_glob "beta_eval_{t}_beta{b}_seed{s}.csv"
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import train_val_test_split, resolve_lam   # noqa: E402
from config import SEEDS, DEFAULT_BETA                # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "CVX", "COP", "MPC", "VLO"]


def ticker_sigmas():
    df = pd.read_csv(os.path.join(BASE, "data", "merged_dataset.csv"), parse_dates=["date"])
    sig = {}
    for t, g in df.groupby("ticker"):
        train_df, _, _ = train_val_test_split(g.sort_values("date").reset_index(drop=True))
        sig[t] = float(train_df["daily_return"].std())
    return sig


def split_one(d, sigma, lam, beta, marl):
    a = d["action"] == 1
    ret = float((d["fin_return"] * a).sum())
    esg = float((lam * (1 - d["esg_score"]) * sigma * a).sum())
    crowd = float((beta * (d["invest_count"] - 1) * sigma * a).sum()) if marl else 0.0
    logged = float(d["reward"].sum())
    return dict(return_=ret, esg_penalty=-esg, crowding_penalty=-crowd,
                total_reward=logged, invest_days=int(a.sum()),
                recon_error=abs(ret - esg - crowd - logged))


def summarise(rows, cols):
    m = rows.groupby("ticker")[cols].mean().reindex([t for t in ORDER if t in set(rows.ticker)])
    m.loc["TOTAL"] = m.sum()
    return m.round(4).rename(columns={"return_": "return"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(BASE, "outputs_v5"))
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--beta", type=float, default=DEFAULT_BETA)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--marl_glob", default="marl_eval_{t}_seed{s}.csv")
    ap.add_argument("--single_glob", default="single_eval_{t}_seed{s}.csv")
    ap.add_argument("--prefix", default="reward_split")
    args = ap.parse_args()

    lam = resolve_lam(args.lam, BASE)
    sig = ticker_sigmas()
    rows = []
    for model, pat, marl in [("MARL DQN", args.marl_glob, True),
                             ("Single-Agent DQN", args.single_glob, False)]:
        if not pat:
            continue
        for s in args.seeds:
            for t in ORDER:
                f = os.path.join(args.out_dir, pat.format(t=t, s=s, b=args.beta))
                if not os.path.exists(f):
                    continue
                rows.append(dict(model=model, ticker=t, seed=s,
                                 **split_one(pd.read_csv(f), sig[t], lam, args.beta, marl)))
    r = pd.DataFrame(rows)
    print(f"lam={lam} beta={args.beta}  max reconstruction error = {r.recon_error.max():.2e}")
    r.round(6).to_csv(os.path.join(args.out_dir, f"{args.prefix}_by_seed.csv"), index=False)

    cols = ["return_", "esg_penalty", "crowding_penalty", "total_reward", "invest_days"]
    for model, name, c in [("MARL DQN", "marl", cols),
                           ("Single-Agent DQN", "single", [x for x in cols if x != "crowding_penalty"])]:
        sub = r[r.model == model]
        if sub.empty:
            continue
        m = summarise(sub, c)
        m.to_csv(os.path.join(args.out_dir, f"{args.prefix}_{name}.csv"))
        print(f"\n{model}\n{m.to_string()}")


if __name__ == "__main__":
    main()
