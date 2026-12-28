"""
pilot_experiments.py
Tasks 2 and 3 of the research guidelines: is sequential RL needed (RQ1), and
does ESG information add value (RQ2)?

Pilot: AAPL, JPM, XOM; seeds 42, 43, 44; v6 data (next-open execution, no ESG
back-fill). Every DQN uses the same network, episodes and hyperparameters.

Task 2, decision horizon
  dqn_g99    gamma 0.99, the existing model. Also condition E1 / M3.
  dqn_g50    gamma 0.50
  dqn_g0     gamma 0: immediate reward only. With this code that is exactly a
             neural epsilon-greedy contextual bandit with a replay buffer.
  bandit     linear epsilon-greedy contextual bandit. Learns only from the
             reward of the action it took; no replay, no next-state target.
  ridge      full-information regression of the return; invest if the
             predicted return beats the ESG penalty. Alpha chosen on 2023.
  mlp_reg    same rule, with the DQN's network size as the regressor

Task 3, ESG controls (gamma 0.99)
  E0_lam0         lambda = 0, ESG still in the state. Also condition M1.
  E2_const        every score = 0.5
  E2b_matched     constant = the ticker's own training mean, so the average
                  penalty matches the original
  E3_perm1..3     another ticker's score history (3 fixed permutations with no
                  ticker keeping its own; years are never shuffled)
  E4_reversed     1 - score
  M0_no_esg       ESG in neither the state nor the reward
  M2_reward_only  ESG in the reward but hidden from the state

Every policy is scored with the same yardstick: the original ESG scores, the
same lambda, and financial metrics. 2024 was already used in the November
paper, so all 2024 results are exploratory.

Usage:  python src/pilot_experiments.py [--jobs 8] [--episodes 100]
Finished runs are skipped, so it can be stopped and restarted.
"""

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one core per run; runs go in parallel

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SRC  = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, BASE)

from config import RETURN_COL, load_dataset                               # noqa: E402
from dqn_agent import DQNAgent                                            # noqa: E402
from environment import ESGTradingEnv, FEATURE_COLS                       # noqa: E402
from train import compute_metrics, resolve_lam, run_episode, train_val_test_split  # noqa: E402

OUT     = os.path.join(BASE, "outputs_pilot_v6")
TICKERS = ["AAPL", "JPM", "XOM"]
SEEDS   = [42, 43, 44]
NO_ESG  = [c for c in FEATURE_COLS if c != "esg_score"]
ALPHAS  = [0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]

# name: (method, gamma, use_lambda, ESG transform, ESG visible in the state)
CONDITIONS = {
    "dqn_g99":        ("dqn",    0.99, True,  "original", True),
    "dqn_g50":        ("dqn",    0.50, True,  "original", True),
    "dqn_g0":         ("dqn",    0.00, True,  "original", True),
    "bandit":         ("bandit", None, True,  "original", True),
    "ridge":          ("ridge",  None, True,  "original", True),
    "mlp_reg":        ("mlp",    None, True,  "original", True),
    "E0_lam0":        ("dqn",    0.99, False, "original", True),
    "E2_const":       ("dqn",    0.99, True,  "const",    True),
    "E2b_matched":    ("dqn",    0.99, True,  "matched",  True),
    "E3_perm1":       ("dqn",    0.99, True,  "perm1",    True),
    "E3_perm2":       ("dqn",    0.99, True,  "perm2",    True),
    "E3_perm3":       ("dqn",    0.99, True,  "perm3",    True),
    "E4_reversed":    ("dqn",    0.99, True,  "reversed", True),
    "M0_no_esg":      ("dqn",    0.99, False, "original", False),
    "M2_reward_only": ("dqn",    0.99, True,  "original", False),
}


def permutation(tickers, k):
    """Fixed map ticker -> ticker whose score history it gets. No ticker keeps
    its own scores, and no ticker gets the same donor in two permutations."""
    rng = np.random.default_rng(1000)
    maps = []
    while len(maps) < k:
        p = dict(zip(tickers, map(str, rng.permutation(tickers))))
        if all(p[t] != t and all(p[t] != m[t] for m in maps) for t in tickers):
            maps.append(p)
    return maps[-1]


def transformed_scores(df_all, ticker, how):
    """The ESG column the agent is trained and evaluated with."""
    df = df_all[df_all["ticker"] == ticker]
    e = df["esg_score"].to_numpy(dtype=float)
    if how == "original":
        return e
    if how == "const":
        return np.full(len(e), 0.5)
    if how == "matched":
        return np.full(len(e), float(train_val_test_split(df)[0]["esg_score"].mean()))
    if how == "reversed":
        return 1.0 - e
    donor = permutation(sorted(df_all["ticker"].unique()), int(how[-1]))[ticker]
    other = df_all[df_all["ticker"] == donor].set_index("date")["esg_score"]
    return other.loc[df["date"]].to_numpy(dtype=float)


class LinearBandit:
    """Epsilon-greedy contextual bandit, one ridge regression per action."""

    def __init__(self, dim, eps_end=0.05, eps_decay=0.995):
        self.A = [np.eye(dim + 1) for _ in range(2)]
        self.b = [np.zeros(dim + 1) for _ in range(2)]
        self.w = np.zeros((2, dim + 1))
        self.eps, self.eps_end, self.eps_decay = 1.0, eps_end, eps_decay

    def select_action(self, state, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randrange(2)
        return int(np.argmax(self.w @ np.append(state, 1.0)))

    def push(self, s, a, r, _next, _done):
        x = np.append(s, 1.0)
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
        self.w[a] = np.linalg.solve(self.A[a], self.b[a])

    def learn(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)


def run_one(cond, ticker, seed, lam_ref, episodes):
    torch.set_num_threads(1)
    t0 = time.time()
    method, gamma, use_lam, how, visible = CONDITIONS[cond]
    lam = lam_ref if use_lam else 0.0
    cols = FEATURE_COLS if visible else NO_ESG

    df_all = load_dataset()
    df = df_all[df_all["ticker"] == ticker].copy()
    df["esg_ref"] = df["esg_score"]
    df["esg_score"] = transformed_scores(df_all, ticker, how)
    train, val, test = train_val_test_split(df)
    sigma = float(train[RETURN_COL].std())
    scaler = StandardScaler().fit(train[cols].values)
    env = {k: ESGTradingEnv(d, lam=lam, scaler=scaler, sigma=sigma, feature_cols=cols)
           for k, d in (("train", train), ("val", val), ("test", test))}

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rewards, extra = [], {}
    if method in ("dqn", "bandit"):
        agent = (DQNAgent(state_dim=len(cols), action_dim=2, lr=1e-3, gamma=gamma,
                          eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                          batch_size=64, target_update=100)
                 if method == "dqn" else LinearBandit(len(cols)))
        for _ in range(episodes):
            rewards.append(run_episode(env["train"], agent, train=True)[0])
        agent.eps = 0.0
        actions = {k: [h["action"] for h in run_episode(env[k], agent, train=False)[1]]
                   for k in ("val", "test")}
    else:
        # The return is seen every day whatever the action, so regress it directly.
        y = train[RETURN_COL].to_numpy()
        mu, sd = y.mean(), y.std()
        if method == "ridge":
            fits = [Ridge(alpha=a).fit(env["train"].states, (y - mu) / sd) for a in ALPHAS]
            yv = (val[RETURN_COL].to_numpy() - mu) / sd
            errs = [float(np.mean((f.predict(env["val"].states) - yv) ** 2)) for f in fits]
            best = int(np.argmin(errs))
            model, extra["alpha"] = fits[best], ALPHAS[best]
        else:
            model = MLPRegressor(hidden_layer_sizes=(128, 64), learning_rate_init=1e-3, batch_size=64,
                                 max_iter=episodes, random_state=seed, n_iter_no_change=episodes)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # "not converged": budget is matched on purpose
                model.fit(env["train"].states, (y - mu) / sd)
        actions = {}
        for k, d in (("val", val), ("test", test)):
            pred = model.predict(env[k].states) * sd + mu
            actions[k] = (pred > lam * (1.0 - d["esg_score"].to_numpy()) * sigma).astype(int).tolist()

    # Same yardstick for every policy: original scores, reference lambda.
    row = {"condition": cond, "ticker": ticker, "seed": seed, "lam_train": lam,
           "gamma": gamma, "sigma": sigma, **extra}
    daily = []
    for k, d in (("val", val), ("test", test)):
        a, r, e = np.array(actions[k]), d[RETURN_COL].to_numpy(), d["esg_ref"].to_numpy()
        reward = a * (r - lam_ref * (1.0 - e) * sigma)
        out = pd.DataFrame({"split": k, "date": d["date"].dt.date.astype(str).to_numpy(),
                            "action": a, "reward": reward, "esg_score": e, "fin_return": r})
        daily.append(out)
        row.update({f"{k}_{m}": v for m, v in compute_metrics(out.to_dict("records"), lam_ref).items()})
    row["seconds"] = round(time.time() - t0, 1)

    name = f"{cond}_{ticker}_seed{seed}"
    pd.concat(daily).to_csv(os.path.join(OUT, "daily", name + ".csv"), index=False, lineterminator="\n")
    if rewards:
        pd.DataFrame({"episode": range(1, len(rewards) + 1), "reward": rewards}).to_csv(
            os.path.join(OUT, "curves", name + ".csv"), index=False, lineterminator="\n")
    with open(os.path.join(OUT, "runs", name + ".json"), "w") as f:   # written last = finished
        json.dump(row, f, indent=1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, min(12, os.cpu_count() - 4)))
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()
    import run_all as ra
    ra.keep_awake()
    for d in ("daily", "curves", "runs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    lam = resolve_lam(None, BASE)

    ra.MANIFEST_PATH = os.path.join(OUT, "run_manifest.json")
    manifest = ra.new_manifest(1)
    tickers9 = sorted(load_dataset()["ticker"].unique())
    manifest["config"] = {
        "tickers": TICKERS, "seeds": SEEDS, "episodes": args.episodes, "lambda": lam,
        "conditions": {k: dict(zip(("method", "gamma", "use_lambda", "esg", "esg_in_state"), v))
                       for k, v in CONDITIONS.items()},
        "permutations": {f"perm{k}": permutation(tickers9, k) for k in (1, 2, 3)}}
    ra.write_manifest(manifest)

    todo = [(c, t, s) for t in TICKERS for s in SEEDS for c in CONDITIONS
            if not os.path.exists(os.path.join(OUT, "runs", f"{c}_{t}_seed{s}.json"))]
    total = len(CONDITIONS) * len(TICKERS) * len(SEEDS)
    print(f"lambda={lam}; {len(todo)} of {total} runs to do", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(run_one, *j, lam, args.episodes) for j in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            print(f"[{i}/{len(todo)}] {(time.time() - t0) / 60:.1f} min  {r['condition']:<15}"
                  f"{r['ticker']} {r['seed']}  return={r['test_cumulative_return']:.3f}  "
                  f"invested={r['test_invest_rate']:.2f}  ({r['seconds']}s)", flush=True)

    rows = [json.load(open(os.path.join(OUT, "runs", f"{c}_{t}_seed{s}.json")))
            for c in CONDITIONS for t in TICKERS for s in SEEDS]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "all_runs.csv"), index=False, lineterminator="\n")
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    manifest["seconds"] = round(time.time() - t0, 1)
    ra.write_manifest(manifest)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
