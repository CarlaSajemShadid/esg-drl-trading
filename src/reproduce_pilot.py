"""
reproduce_pilot.py - Task 1 pilot reproduction (Dr. Fu's winter-break guidelines).

Retrains the single-agent ESG DQN on the pilot stocks (AAPL, JPM, XOM) with
seeds 42, 43, 44 using the ORIGINAL data and configuration, then compares the
new results with the saved v1.0 results in outputs_v5/.

Saved results are never overwritten: new runs go to outputs_repro_pilot/ and
figures_repro_pilot/.

Usage
-----
    python src/reproduce_pilot.py                  # train, then compare
    python src/reproduce_pilot.py --compare_only   # compare existing runs only
    python src/reproduce_pilot.py --tickers AAPL --seeds 42 --episodes 5  # smoke test

Outputs (in outputs_repro_pilot/)
---------------------------------
    run_manifest.json          commit, data checksums, packages, steps, runtimes
    reproduce_pilot.log        full console output
    comparison_by_seed.csv     one row per ticker x seed: action agreement,
                               reward differences and every metric, new vs saved
    comparison_report.md       the same, readable, with a verdict per run
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

SRC  = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, BASE)

# v1.0 results came from the archived v1 dataset and lambda; set this before
# importing train (and it is passed on to the train.py subprocesses).
os.environ["ESG_DATA_VERSION"] = "v1"

from train import compute_metrics  # noqa: E402

SAVED_DIR = os.path.join(BASE, "outputs_v5")
OUT_DIR   = os.path.join(BASE, "outputs_repro_pilot")
FIG_DIR   = os.path.join(BASE, "figures_repro_pilot")

PILOT_TICKERS = ["AAPL", "JPM", "XOM"]
PILOT_SEEDS   = [42, 43, 44]
METRICS = ["total_reward", "invest_rate", "avg_esg_invested", "avg_return",
           "sharpe_like", "cumulative_return", "ann_return", "max_drawdown"]
TOL = 1e-4   # metric values are saved rounded to 4-6 decimals


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def train_ticker(ticker, seeds, episodes, fh, manifest, write_manifest):
    cmd = [sys.executable, os.path.join(SRC, "train.py"), "--ticker", ticker,
           "--seeds", *map(str, seeds), "--episodes", str(episodes),
           "--out_dir", OUT_DIR, "--fig_dir", FIG_DIR]
    log(f"\n{'=' * 60}\n  Training {ticker}  seeds {seeds}  ({episodes} episodes)"
        f"\n  started {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'=' * 60}", fh)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=BASE, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
        fh.write(line)
        fh.flush()
    proc.wait()
    elapsed = time.time() - t0
    manifest["steps"].append({"ticker": ticker, "seeds": seeds, "episodes": episodes,
                              "returncode": proc.returncode, "seconds": round(elapsed, 1)})
    write_manifest(manifest)
    if proc.returncode != 0:
        log(f"[ERROR] train.py failed for {ticker} (rc={proc.returncode})", fh)
        sys.exit(1)
    log(f"  [OK] {ticker} in {elapsed / 60:.1f} min", fh)


def compare_run(ticker, seed):
    """Compare one new eval log with the saved one. Returns a dict row."""
    new_path   = os.path.join(OUT_DIR,   f"single_eval_{ticker}_seed{seed}.csv")
    saved_path = os.path.join(SAVED_DIR, f"single_eval_{ticker}_seed{seed}.csv")
    row = {"ticker": ticker, "seed": seed}
    if not os.path.exists(new_path) or not os.path.exists(saved_path):
        row["verdict"] = "MISSING " + ("new" if not os.path.exists(new_path) else "saved") + " log"
        return row

    new, saved = pd.read_csv(new_path), pd.read_csv(saved_path)
    row["days_new"], row["days_saved"] = len(new), len(saved)
    n = min(len(new), len(saved))
    if "date" in new.columns and "date" in saved.columns:
        row["same_dates"] = bool((new["date"].iloc[:n].values == saved["date"].iloc[:n].values).all())
    row["action_agreement"] = round(float((new["action"].iloc[:n].values ==
                                           saved["action"].iloc[:n].values).mean()), 4)
    row["max_abs_reward_diff"] = float(np.abs(new["reward"].iloc[:n].values -
                                              saved["reward"].iloc[:n].values).max())

    m_new, m_saved = compute_metrics(new.to_dict("records"), None), \
                     compute_metrics(saved.to_dict("records"), None)
    worst = 0.0
    for k in METRICS:
        a, b = float(m_new[k]), float(m_saved[k])
        row[f"{k}_new"], row[f"{k}_saved"] = a, b
        if not (np.isnan(a) and np.isnan(b)):
            worst = max(worst, abs(a - b) if not (np.isnan(a) or np.isnan(b)) else np.inf)
    row["max_metric_diff"] = worst

    if row["days_new"] != row["days_saved"]:
        row["verdict"] = "DIFFERENT evaluation period"
    elif row["action_agreement"] == 1.0 and worst <= TOL:
        row["verdict"] = "EXACT"
    elif row["action_agreement"] >= 0.95 and worst <= 0.01:
        row["verdict"] = "CLOSE"
    else:
        row["verdict"] = "DIFFERENT"
    return row


def write_report(rows, manifest, path):
    df = pd.DataFrame(rows)
    lines = ["# Pilot reproduction: single-agent ESG DQN, v1.0 configuration", "",
             f"- Generated: {time.strftime('%Y-%m-%d %H:%M')}",
             f"- Code: `{manifest['git'].get('describe')}` on branch `{manifest['git'].get('branch')}`",
             f"- Saved results: `outputs_v5/` (tag `v1.0-nov27-paper`)",
             f"- New results: `outputs_repro_pilot/`",
             f"- Data: `data/merged_dataset.csv`, same content as v1.0 (line endings aside); lambda = 0.05",
             "",
             "Verdicts: **EXACT** = every action and metric identical (within 1e-4); "
             "**CLOSE** = at least 95% of actions agree and metrics within 0.01; "
             "**DIFFERENT** = anything else.", "",
             "| Ticker | Seed | Verdict | Action agreement | Cum. return new / saved | "
             "Sharpe-like new / saved | Invest rate new / saved |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if "action_agreement" not in r:
            lines.append(f"| {r['ticker']} | {r['seed']} | {r['verdict']} | | | | |")
            continue
        lines.append(
            f"| {r['ticker']} | {r['seed']} | {r['verdict']} | {r['action_agreement']:.1%} | "
            f"{r['cumulative_return_new']:.4f} / {r['cumulative_return_saved']:.4f} | "
            f"{r['sharpe_like_new']:.4f} / {r['sharpe_like_saved']:.4f} | "
            f"{r['invest_rate_new']:.4f} / {r['invest_rate_saved']:.4f} |")
    if "verdict" in df:
        counts = df["verdict"].value_counts().to_dict()
        lines += ["", "**Summary:** " + ", ".join(f"{v} {k}" for k, v in counts.items()), ""]
    lines += ["Full per-metric values: `comparison_by_seed.csv`. "
              "Packages and data checksums: `run_manifest.json`.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=PILOT_TICKERS)
    ap.add_argument("--seeds", type=int, nargs="+", default=PILOT_SEEDS)
    ap.add_argument("--episodes", type=int, default=100,
                    help="training episodes (100 = original configuration)")
    ap.add_argument("--compare_only", action="store_true",
                    help="skip training; compare runs already in outputs_repro_pilot/")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    import run_all  # reuse the manifest helpers
    run_all.MANIFEST_PATH = os.path.join(OUT_DIR, "run_manifest.json")
    manifest = run_all.new_manifest(start_from=1)
    manifest["purpose"] = "Task 1 pilot reproduction of v1.0 single-agent results"
    manifest["config"] = {"tickers": args.tickers, "seeds": args.seeds,
                          "episodes": args.episodes, "saved_results": "outputs_v5",
                          "outputs": "outputs_repro_pilot", "figures": "figures_repro_pilot"}
    run_all.write_manifest(manifest)

    with open(os.path.join(OUT_DIR, "reproduce_pilot.log"),
              "a" if args.compare_only else "w", encoding="utf-8") as fh:
        log(f"Pilot reproduction  started {time.strftime('%Y-%m-%d %H:%M:%S')}  "
            f"(commit {manifest['git']['describe']})", fh)
        if not args.compare_only:
            for t in args.tickers:
                train_ticker(t, args.seeds, args.episodes, fh, manifest, run_all.write_manifest)

        rows = [compare_run(t, s) for t in args.tickers for s in args.seeds]
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "comparison_by_seed.csv"), index=False)
        write_report(rows, manifest, os.path.join(OUT_DIR, "comparison_report.md"))
        manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        run_all.write_manifest(manifest)

        log("\nComparison with saved v1.0 results:", fh)
        for r in rows:
            log(f"  {r['ticker']:5s} seed {r['seed']}: {r['verdict']:28s} "
                f"actions agree {r.get('action_agreement', float('nan')):.1%}", fh)
        log(f"\nReport -> {os.path.join(OUT_DIR, 'comparison_report.md')}", fh)


if __name__ == "__main__":
    main()
