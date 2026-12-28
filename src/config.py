"""
config.py
Central hyperparameter config imported by every script.
LAM is intentionally absent: it is selected on the 2023 validation set
by ablation_lambda.py and written to SELECTED_LAMBDA_FILE.
"""

import os

import pandas as pd

# Lambda sweep grid (sigma-scaled reward makes these dimensionless)
LAMBDAS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

# Beta sweep grid for MARL competition penalty (unchanged)
BETAS = [0.0, 0.01, 0.05, 0.10]

# Default beta for main MARL experiments
DEFAULT_BETA = 0.05

# Seeds for multi-seed evaluation
SEEDS = [42, 43, 44]

# Calendar-year split boundaries
VAL_YEAR  = 2023   # validation year — used only for lambda selection
TEST_YEAR = 2024   # held-out test set — never used for tuning

# -----------------------------------------------------------------------
# Data version
#   v6 (default): no ESG back-fill, trades filled at the next open.
#   v1          : the archived Nov 27 dataset, kept unchanged. It assumes a
#                 trade at the same close the features come from. Used only to
#                 reproduce v1.0 (reproduce_pilot.py sets it).
# Choose with the environment variable ESG_DATA_VERSION.
# -----------------------------------------------------------------------
DATA_VERSION = os.environ.get("ESG_DATA_VERSION", "v6")
_FILES = {
    "v6": ("merged_dataset_v6.csv", "selected_lambda_v6.json"),
    "v1": ("merged_dataset.csv",    "selected_lambda.json"),
}
if DATA_VERSION not in _FILES:
    raise ValueError(f"ESG_DATA_VERSION must be one of {sorted(_FILES)}, got {DATA_VERSION!r}")

# ablation_lambda.py writes the chosen lambda here; other scripts read it
DATA_FILE, SELECTED_LAMBDA_FILE = _FILES[DATA_VERSION]

# Column holding the return a day's trade actually earns. Rewards, labels,
# sigma and every performance metric use this column. Features do not.
RETURN_COL = "trade_return"


def load_dataset():
    """Load the dataset for DATA_VERSION, always with a trade_return column."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = pd.read_csv(os.path.join(base, "data", DATA_FILE), parse_dates=["date"])
    if DATA_VERSION == "v1":
        df[RETURN_COL] = df["daily_return"]   # v1.0 earned the close-to-close return
    elif RETURN_COL not in df.columns:
        raise ValueError(f"{DATA_FILE} has no {RETURN_COL} column; run prepare_data.py")
    return df
