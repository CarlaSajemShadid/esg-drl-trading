"""
run_all.py
Run the entire ESG project pipeline from start to finish.

Usage:
    python esg_project/run_all.py

Step order
----------
  1.   prepare_data.py           build data/merged_dataset.csv
  2.   check_leak.py             verify no look-ahead leak in features
  3.   ablation_lambda.py        sweep lambda on 2023 val set → selected_lambda.json
  4a-i train.py × 9             single-agent DQN, seeds 42 43 44, all 9 tickers
  5.   baselines.py              LR / RF / MLP / Non-ESG-DQN (AAPL)
  6.   compare_oil.py            RF vs ESG DQN, oil + tech sectors
  7.   train_marl.py             MARL, all 9 tickers, seeds 42 43 44
  8.   ablation_beta.py          sweep beta {0, 0.01, 0.05, 0.10}, seed 42
  9.   compare_single_vs_marl.py single vs MARL, mean/std over seeds
  10.  make_lncs_figures.py      generate all LNCS figures from saved CSVs

All outputs go to outputs_v5/   All figures go to figures_v5_lncs/
selected_lambda.json is written at the end of step 3 and read by all
subsequent training steps.  The pipeline stops immediately if that file
is missing at the start of step 4.
"""

import json
import os
import subprocess
import sys
import time

PYTHON = sys.executable
BASE   = os.path.dirname(os.path.abspath(__file__))
SRC    = os.path.join(BASE, "src")
OUT    = os.path.join(BASE, "outputs_v5")
FIG    = os.path.join(BASE, "figures_v5_lncs")
LAM_JSON = os.path.join(BASE, "selected_lambda.json")

ALL9  = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "CVX", "COP", "MPC", "VLO"]
SEEDS = ["42", "43", "44"]


def _s(label, *parts):
    return (label, [PYTHON] + list(parts))


# ---------------------------------------------------------------------------
# Build the full step list
# ---------------------------------------------------------------------------

STEPS = (
    [
        _s("Step 1   - Prepare data",
           os.path.join(SRC, "prepare_data.py")),

        _s("Step 2   - Leak check  (lag features + FEATURE_COLS guard)",
           os.path.join(SRC, "check_leak.py")),

        _s("Step 3   - Lambda ablation  (2023 val set, seed 42, 50 eps → selected_lambda.json)",
           os.path.join(SRC, "ablation_lambda.py"),
           "--seeds", "42", "--out_dir", OUT, "--fig_dir", FIG),
    ]
    + [
        _s(f"Step 4{chr(96 + i)} - Single-agent DQN  {t}  (seeds 42 43 44, 100 eps)",
           os.path.join(SRC, "train.py"),
           "--ticker", t, "--seeds", *SEEDS, "--out_dir", OUT, "--fig_dir", FIG)
        for i, t in enumerate(ALL9, 1)
    ]
    + [
        _s("Step 5   - Baselines  (AAPL: LR / RF / MLP / Non-ESG-DQN)",
           os.path.join(SRC, "baselines.py"),
           "--ticker", "AAPL", "--out_dir", OUT),

        _s("Step 6   - Oil & Tech sector comparison  (RF vs ESG DQN)",
           os.path.join(SRC, "compare_oil.py"),
           "--out_dir", OUT, "--fig_dir", FIG),

        _s("Step 7   - MARL training + evaluation  (all 9 tickers, seeds 42 43 44, 100 eps)",
           os.path.join(SRC, "train_marl.py"),
           "--seeds", *SEEDS, "--out_dir", OUT, "--fig_dir", FIG),

        _s("Step 8   - Beta ablation  (seed 42, 100 eps per beta)",
           os.path.join(SRC, "ablation_beta.py"),
           "--seeds", "42", "--out_dir", OUT, "--fig_dir", FIG),

        _s("Step 9   - Single-agent vs MARL comparison  (all tickers, mean/std over seeds)",
           os.path.join(SRC, "compare_single_vs_marl.py"),
           "--out_dir", OUT, "--fig_dir", FIG),

        _s("Step 10  - Generate LNCS figures from saved CSVs",
           os.path.join(SRC, "make_lncs_figures.py"),
           "--out_dir", OUT, "--fig_dir", FIG),
    ]
)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

LOG_PATH = os.path.join(OUT, "pipeline_v5.log")
_log_fh = None

# Estimated seconds per step, from the v4 timings in outputs_v4/pipeline_v4.log
# (~3.85 s per single-agent episode, ~81 s per 9-ticker MARL episode).
EST_SECONDS = (
    [10, 10, 9 * 7 * 50 * 3.85]          # prep, leak check, lambda sweep 9 tickers x 7 lambdas x 50 eps
    + [3 * 100 * 3.85] * 9               # train.py, 3 seeds x 100 eps per ticker
    + [3 * 100 * 3.85 + 30,              # baselines (Non-ESG DQN, 3 seeds)
       30,                               # compare_oil
       3 * 8100,                         # MARL, 3 seeds
       4 * 8100,                         # beta ablation, 4 betas, 9 tickers
       90,                               # single vs MARL
       30]                               # LNCS figures
)


def log(msg=""):
    sys.stdout.write(msg + "\n"); sys.stdout.flush()
    if _log_fh:
        _log_fh.write(msg + "\n"); _log_fh.flush()


def keep_awake():
    """Stop Windows from sleeping while this process runs (released on exit)."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        log("  Keep-awake ON (system sleep blocked until the pipeline exits)")


def run_step(n, label, cmd):
    log(f"\n{'='*60}\n  [{n}] {label}\n  started {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'='*60}\n")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=BASE, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(line); sys.stdout.flush()
        _log_fh.write(line); _log_fh.flush()
    proc.wait()
    elapsed = time.time() - t0
    if proc.returncode != 0:
        log(f"\n[ERROR] Step {n} ({label}) failed  rc={proc.returncode}  ({elapsed:.0f}s)")
        log(f"  Fix the error above, then resume with:  python esg_project/run_all.py --start_from {n}")
        sys.exit(1)
    log(f"\n  [OK] Step {n}  ({elapsed:.0f}s)")


def _check_lambda_json():
    if not os.path.exists(LAM_JSON):
        log(
            f"\n[ERROR] selected_lambda.json not found at {LAM_JSON}\n"
            "  Step 3 (ablation_lambda.py) must complete successfully before\n"
            "  any training step runs.  Never fall back to a default lambda.\n"
            "  Re-run from step 3 to generate it."
        )
        sys.exit(1)
    with open(LAM_JSON) as f:
        lam = json.load(f)["lambda"]
    log(f"\n  selected_lambda.json present  ->  lambda = {lam}")


if __name__ == "__main__":
    # Resume support: python run_all.py --start_from N  (N = position in the
    # step list, 1 = Step 1, 4 = Step 4a ... 12 = Step 4i, 13 = Step 5, ... 18 = Step 10)
    start_from = 1
    if "--start_from" in sys.argv:
        start_from = int(sys.argv[sys.argv.index("--start_from") + 1])

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    # Fresh run starts a new log; a resumed run appends to it.
    _log_fh = open(LOG_PATH, "w" if start_from == 1 else "a", encoding="utf-8", buffering=1)
    wall_start = time.time()
    log(f"\nESG pipeline v5  ({'fresh run' if start_from == 1 else f'RESUME from step {start_from}'})")
    log(f"  started : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  outputs -> {OUT}\n  figures -> {FIG}\n  log     -> {LOG_PATH}")
    keep_awake()

    # Fresh run: delete any stale lambda file so step 3 always produces a new one.
    # Resumed run past step 3: keep it, the earlier step 3 already wrote it.
    if start_from <= 3 and os.path.exists(LAM_JSON):
        os.remove(LAM_JSON)
        log(f"  Deleted stale {LAM_JSON}")

    log("\n  Step list (est. duration):")
    for n, (label, _) in enumerate(STEPS, 1):
        mark = "  (skip)" if n < start_from else ""
        log(f"   {n:2d}. {label}   ~{EST_SECONDS[n-1]/60:.0f} min{mark}")
    remaining = sum(EST_SECONDS[start_from - 1:])
    log(f"\n  Estimated remaining: {remaining/3600:.1f} h  ->  finish ~ "
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + remaining))}")

    for step_idx, (label, cmd) in enumerate(STEPS):
        if step_idx + 1 < start_from:
            continue
        # Before any training step, confirm the lambda file exists.
        if step_idx >= 3:
            _check_lambda_json()

        run_step(step_idx + 1, label, cmd)

    log(f"\n{'='*60}")
    log(f"  Pipeline complete!   total: {(time.time() - wall_start)/60:.1f} min")
    log(f"  Results  -> {OUT}")
    log(f"  Figures  -> {FIG}")
    log(f"  Log      -> {LOG_PATH}")
    log(f"{'='*60}\n")
