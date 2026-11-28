"""
config.py
Central hyperparameter config imported by every script.
LAM is intentionally absent: it is selected on the 2023 validation set
by ablation_lambda.py and written to SELECTED_LAMBDA_FILE.
"""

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

# ablation_lambda.py writes the chosen lambda here; other scripts read it
SELECTED_LAMBDA_FILE = "selected_lambda.json"
