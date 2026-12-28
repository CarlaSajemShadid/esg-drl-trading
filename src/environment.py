"""
environment.py
Single-agent RL environment for ESG-aware investment decisions.

HOW IT WORKS:
  - One "episode" = the agent walks through every trading day in the dataset one at a time.
  - At each day (step), the agent sees 6 numbers describing the stock (the "state").
  - The agent picks an action: 0 = skip (do nothing), 1 = invest today.
  - If it invests, it earns a reward = today's return MINUS an ESG penalty.
    High-ESG stocks get a smaller penalty, encouraging the agent to favor
    sustainable companies even if returns are similar.
  - The environment tracks every decision so we can analyse it later.

State  : [daily_return_lag1, volatility_lag1, volume_zscore_lag1, momentum_5_lag1, momentum_20_lag1, esg_score]
Action : 0 = skip, 1 = invest
Reward : financial_return - lam * (1 - ESG_score) * sigma
         financial_return = trade_return: buy at today's open, sell at the
         next open (see prepare_data.py). The state only uses data up to
         yesterday's close, so the order can really be placed.
         sigma = training-set trade_return std (passed in by caller, keeps penalty
         on the same scale as returns regardless of ticker volatility)
"""

import numpy as np

from config import RETURN_COL


# These are the 6 columns the agent sees as its "state" at each time step.
FEATURE_COLS = [
    "daily_return_lag1",   # yesterday's return (no look-ahead)
    "volatility_lag1",     # yesterday's 20-day rolling volatility
    "volume_zscore_lag1",  # yesterday's volume z-score
    "momentum_5_lag1",     # yesterday's 5-day momentum
    "momentum_20_lag1",    # yesterday's 20-day momentum
    "esg_score",           # ESG score 0-1 (annual, known before trading day)
]


class ESGTradingEnv:
    """
    One episode = one pass through the provided dataset rows.

    Parameters
    ----------
    data       : pd.DataFrame  - rows from merged_dataset.csv (one ticker)
    lam        : float         - ESG penalty weight (lambda).
                                 Higher = agent cares more about ESG, less about raw return.
    scaler     : sklearn scaler (fit on train set) or None for raw features.
                 Always pass a scaler so the neural network sees normalised inputs.
    sigma      : float         - training-set daily_return std for this ticker.
                                 Scales the ESG penalty so lam is dimensionless across tickers.
                                 Caller computes: train_df[RETURN_COL].std()
    feature_cols : list or None - state columns (default FEATURE_COLS). The
                 ESG ablations use it to hide esg_score from the agent.
    """

    def __init__(self, data, lam=0.1, scaler=None, sigma=1.0, feature_cols=None):
        cols = list(feature_cols) if feature_cols is not None else FEATURE_COLS
        self.data    = data.reset_index(drop=True)
        self.lam     = lam
        self.sigma   = sigma
        self.scaler  = scaler
        self.n_steps = len(self.data)
        self.state_dim  = len(cols)
        self.action_dim = 2  # 0 = skip, 1 = invest

        # Pre-scale all states up front so we don't repeat it every step.
        raw = self.data[cols].values.astype(np.float32)
        self.states = scaler.transform(raw) if scaler else raw

    # ------------------------------------------------------------------
    # Gym-style interface (reset / step) — same pattern as OpenAI Gym
    # ------------------------------------------------------------------

    def reset(self):
        """Start a new episode from day 0. Returns the first state."""
        self.t = 0
        self.episode_reward = 0.0
        self.history = []  # stores every step's details for later analysis
        return self.states[self.t]

    def step(self, action):
        """
        Take one step (one trading day).

        Parameters
        ----------
        action : int  - 0 = skip, 1 = invest

        Returns
        -------
        next_state : np.array  - state for the next day
        reward     : float     - ESG-adjusted reward for this step
        done       : bool      - True if we've reached the last trading day
        info       : dict      - empty (reserved for future use)
        """
        row = self.data.iloc[self.t]

        if action == 1:
            # Reward = daily stock return minus ESG penalty.
            # A low ESG score (e.g. 0.3) gives a larger penalty, discouraging
            # the agent from investing in unsustainable companies.
            fin_return = float(row[RETURN_COL])
            esg        = float(row["esg_score"])
            reward     = fin_return - self.lam * (1.0 - esg) * self.sigma
        else:
            # Skipping earns zero reward — agent learns when NOT investing is better.
            reward = 0.0

        self.episode_reward += reward

        # Log this step so we can review decisions later.
        self.history.append({
            "t":          self.t,
            "ticker":     row.get("ticker", ""),
            "date":       str(row["date"]),
            "action":     action,
            "reward":     reward,
            "esg_score":  float(row["esg_score"]),
            "fin_return": float(row[RETURN_COL]),
        })

        self.t += 1
        done = (self.t >= self.n_steps)
        # Return zeros for the terminal state — the agent won't use it anyway.
        next_state = self.states[self.t] if not done else np.zeros(self.state_dim, dtype=np.float32)

        return next_state, reward, done, {}

    def __len__(self):
        return self.n_steps   # fixed typo: was n_step2s

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This file defines the single-agent trading environment used in Phase 1 and 2.
#
# The agent steps through every trading day in the dataset one at a time.
# Each day it chooses: 0 = skip (earn nothing) or 1 = invest (earn a reward).
# The reward penalises low-ESG companies so the agent learns to favour
# sustainable stocks even when their raw financial return is similar.
#
# Key class  : ESGTradingEnv
# Used by    : train.py, baselines.py, ablation_lambda.py, compare_rf_dqn.py,
#              compare_oil.py, compare_single_vs_marl.py
# Reward formula : return - lambda * (1 - ESG_score) * sigma