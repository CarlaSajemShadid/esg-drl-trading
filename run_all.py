"""
run_all.py
Run the entire ESG project pipeline from start to finish.

Usage:
    python esg_project/run_all.py              one step at a time
    python esg_project/run_all.py --jobs 9     run independent steps in parallel
    python esg_project/run_all.py --start_from 2 --stop_after 3

Step order
----------
  1.   prepare_data.py           build data/merged_dataset_v6.csv
  2.   check_leak.py             verify no look-ahead leak in features
  3.   ablation_lambda.py        sweep lambda on 2023 val set → selected_lambda.json
  4a-i train.py × 9             single-agent DQN, seeds 42 43 44, all 9 tickers
  5.   baselines.py              LR / RF / MLP / Non-ESG-DQN (AAPL)
  6.   compare_oil.py            RF vs ESG DQN, oil + tech sectors
  7.   train_marl.py             MARL, all 9 tickers, seeds 42 43 44
  8.   ablation_beta.py          sweep beta {0, 0.01, 0.05, 0.10}, seed 42
  9.   compare_single_vs_marl.py single vs MARL, mean/std over seeds
  10.  make_lncs_figures.py      generate all LNCS figures from saved CSVs

All outputs go to outputs_v6/   All figures go to figures_v6/
(outputs_v5/ holds the archived v1.0 results and is never written.)
selected_lambda.json is written at the end of step 3 and read by all
subsequent training steps.  The pipeline stops immediately if that file
is missing at the start of step 4.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata

PYTHON = sys.executable
BASE   = os.path.dirname(os.path.abspath(__file__))
SRC    = os.path.join(BASE, "src")
OUT    = os.path.join(BASE, "outputs_v6")
FIG    = os.path.join(BASE, "figures_v6")
LAM_JSON = os.path.join(BASE, "selected_lambda_v6.json")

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

        _s("Step 3   - Lambda ablation  (2023 val set, seeds 42 43 44, 50 eps → selected_lambda_v6.json)",
           os.path.join(SRC, "ablation_lambda.py"),
           "--seeds", *SEEDS, "--out_dir", OUT, "--fig_dir", FIG),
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

# Steps (numbered from 1) that do not depend on each other. With --jobs N, the
# steps in one group run at the same time; groups still run in order.
PARALLEL_GROUPS = [range(4, 13),    # 4a-4i: one DQN step per ticker
                   range(15, 17)]   # 7 and 8: MARL training and beta ablation

LOG_PATH = os.path.join(OUT, "pipeline_v6.log")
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


def run_step(n, label, cmd, manifest=None, tag=""):
    log(f"\n{'='*60}\n  [{n}] {label}\n  started {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'='*60}\n")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=BASE, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(tag + line); sys.stdout.flush()
        _log_fh.write(tag + line); _log_fh.flush()
    proc.wait()
    elapsed = time.time() - t0
    if manifest is not None:
        manifest["steps"].append({"n": n, "label": label,
                                  "command": ["python" if c == PYTHON else os.path.relpath(c, BASE) if os.path.isabs(c) else c for c in cmd],
                                  "returncode": proc.returncode,
                                  "seconds": round(elapsed, 1)})
        write_manifest(manifest)
    if proc.returncode != 0:
        log(f"\n[ERROR] Step {n} ({label}) failed  rc={proc.returncode}  ({elapsed:.0f}s)")
        log(f"  Fix the error above, then resume with:  python esg_project/run_all.py --start_from {n}")
        sys.exit(1)
    log(f"\n  [OK] Step {n}  ({elapsed:.0f}s)")


# ---------------------------------------------------------------------------
# Run manifest: what code, data and settings produced the outputs
# ---------------------------------------------------------------------------

MANIFEST_PATH = os.path.join(OUT, "run_manifest.json")
DATA_FILES = ["data/merged_dataset_v6.csv", "data/prices_raw_v6.csv", "data/esg_scores.csv",
              "selected_lambda_v6.json"]
PACKAGES   = ["numpy", "pandas", "torch", "scikit-learn", "yfinance", "matplotlib"]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=BASE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _data_checksums():
    out = {}
    for rel in DATA_FILES:
        path = os.path.join(BASE, rel)
        out[rel] = ({"sha256": _sha256(path), "bytes": os.path.getsize(path)}
                    if os.path.exists(path) else None)
    return out


def _package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def write_manifest(manifest):
    """Rewrite the manifest; called at the start and after every step, so an
    interrupted run still records what it did."""
    manifest["data_files"] = _data_checksums()   # data can change during a run
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def new_manifest(start_from):
    status = _git("status", "--porcelain")
    return {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "finished": None,
        "start_from": start_from,
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "describe": _git("describe", "--tags", "--always", "--dirty"),
            "uncommitted_changes": bool(status) if status is not None else None,
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "config": {"tickers": ALL9, "seeds": SEEDS,
                   "outputs": os.path.relpath(OUT, BASE),
                   "figures": os.path.relpath(FIG, BASE),
                   "log": os.path.relpath(LOG_PATH, BASE)},
        "steps": [],
    }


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
    log(f"\nESG pipeline v6  ({'fresh run' if start_from == 1 else f'RESUME from step {start_from}'})")
    log(f"  started : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  outputs -> {OUT}\n  figures -> {FIG}\n  log     -> {LOG_PATH}")
    keep_awake()
    manifest = new_manifest(start_from)
    if start_from > 1 and os.path.exists(MANIFEST_PATH):    # keep the earlier steps' record
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            before = json.load(f)
        manifest["previous_runs"] = before.pop("previous_runs", []) + [before]
    write_manifest(manifest)
    log(f"  manifest -> {MANIFEST_PATH}  (commit {manifest['git']['describe']})")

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

    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    stop_after = int(sys.argv[sys.argv.index("--stop_after") + 1]) if "--stop_after" in sys.argv else len(STEPS)
    n = start_from
    while n <= stop_after:
        # Before any training step, confirm the lambda file exists.
        if n >= 4:
            _check_lambda_json()
        group = next((g for g in PARALLEL_GROUPS if n in g), None)
        if jobs > 1 and group:
            steps = range(n, group.stop)
            with ThreadPoolExecutor(jobs) as ex:
                futures = [ex.submit(run_step, k, *STEPS[k - 1], manifest, f"[{k}] ") for k in steps]
            for f in futures:
                f.result()          # stops the pipeline if a step failed
            n = group.stop
        else:
            run_step(n, *STEPS[n - 1], manifest)
            n += 1

    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    write_manifest(manifest)

    log(f"\n{'='*60}")
    log(f"  Pipeline complete!   total: {(time.time() - wall_start)/60:.1f} min")
    log(f"  Results  -> {OUT}")
    log(f"  Figures  -> {FIG}")
    log(f"  Log      -> {LOG_PATH}")
    log(f"{'='*60}\n")
