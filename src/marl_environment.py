"""
marl_environment.py
Multi-agent RL environment for ESG-aware investment decisions.

WHAT THIS FILE DOES:
  - Extends the single-agent environment to support 5 agents at once
  - Each agent represents one stock ticker (AAPL, MSFT, NVDA, JPM, XOM)
  - Every trading day all 5 agents make their decision simultaneously
  - Adds a "competition penalty" — if multiple agents invest on the same day
    they all get penalised, simulating how crowded trades hurt returns in real markets

Reward formula for each agent:
  reward = trade_return - lambda*(1 - ESG_score)*sigma - beta*competition_count*sigma

  lambda = how much ESG matters (higher = agent avoids low-ESG stocks more)
  beta   = how much competition matters (higher = agents spread out more)
  competition_count = number of OTHER agents also investing today
"""

import numpy as np
from config import RETURN_COL
from environment import FEATURE_COLS  # reuse the same 6 features from single-agent


class MARLTradingEnv:
    """
    Parameters
    ----------
    data_dict : dict[str, pd.DataFrame]  - one dataframe per ticker
    lam       : float - ESG penalty weight (same as single-agent)
    beta      : float - competition penalty weight (new in MARL)
    scalers   : dict[str, scaler] - one normalizer per ticker, fit on training data only
    """

    def __init__(self, data_dict, lam=0.1, beta=0.05, scalers=None, sigmas=None):
        self.lam    = lam
        self.beta   = beta
        # sigmas[ticker] = train-set trade_return std; scales ESG penalty per ticker
        self._sigmas_arg = sigmas  # stored so we can apply after tickers list is built

        # Find dates that ALL tickers have in common so every agent steps together
        date_sets    = [set(df["date"].values) for df in data_dict.values()]
        common_dates = sorted(date_sets[0].intersection(*date_sets[1:]))

        self.tickers   = list(data_dict.keys())
        self.sigmas    = self._sigmas_arg if self._sigmas_arg else {t: 1.0 for t in self.tickers}
        self.n_agents  = len(self.tickers)
        self.dates     = common_dates
        self.n_steps   = len(self.dates)
        self.state_dim  = len(FEATURE_COLS)  # 6 features per agent
        self.action_dim = 2                  # 0=skip, 1=invest

        # Pre-build normalised state arrays for each ticker
        self.states    = {}
        self.data_dict = {}
        for ticker, df in data_dict.items():
            # Keep only the common dates and sort chronologically
            df  = df[df["date"].isin(common_dates)].sort_values("date").reset_index(drop=True)
            raw = df[FEATURE_COLS].values.astype(np.float32)
            # Apply the ticker's scaler if provided
            scaler                 = scalers.get(ticker) if scalers else None
            self.states[ticker]    = scaler.transform(raw) if scaler else raw
            self.data_dict[ticker] = df

    def reset(self):
        """
        Start a new episode from day 0.
        Returns a dictionary of starting states — one state vector per ticker.
        """
        self.t         = 0
        self.histories = {ticker: [] for ticker in self.tickers}
        # Each agent gets its own starting state
        return {ticker: self.states[ticker][0] for ticker in self.tickers}

    def step(self, actions):
        """
        All 5 agents take their action for the current trading day simultaneously.

        Parameters
        ----------
        actions : dict[str, int]  - e.g. {"AAPL": 1, "MSFT": 0, "NVDA": 1, ...}

        Returns
        -------
        next_obs : dict[str, np.array] - next state for each agent
        rewards  : dict[str, float]    - reward earned by each agent today
        done     : bool                - True when we reach the last trading day
        info     : dict                - empty, reserved for future use
        """
        # Count how many agents are investing today (used for competition penalty)
        invest_count = sum(1 for a in actions.values() if a == 1)

        rewards = {}
        for ticker in self.tickers:
            action = actions[ticker]
            row    = self.data_dict[ticker].iloc[self.t]

            if action == 1:
                fin_return  = float(row[RETURN_COL])
                esg         = float(row["esg_score"])
                # Subtract 1 because we don't penalise an agent for its own invest
                competition = invest_count - 1
                sigma  = self.sigmas[ticker]
                # Full reward formula: profit - ESG penalty - competition penalty (both sigma-scaled)
                reward = fin_return - self.lam * (1.0 - esg) * sigma - self.beta * competition * sigma
            else:
                reward = 0.0  # skipping always earns zero

            rewards[ticker] = reward

            # Log every decision for later analysis
            self.histories[ticker].append({
                "t":            self.t,
                "ticker":       ticker,
                "date":         str(row["date"]),
                "action":       action,        # 0=skip, 1=invest
                "reward":       reward,
                "esg_score":    float(row["esg_score"]),
                "fin_return":   float(row[RETURN_COL]),
                "invest_count": invest_count,  # how many agents invested this day
            })

        self.t += 1
        done = self.t >= self.n_steps  # True on the last trading day

        if not done:
            # Give each agent the next day's state
            next_obs = {ticker: self.states[ticker][self.t] for ticker in self.tickers}
        else:
            # Episode over — return zeros (agent won't use this state)
            next_obs = {ticker: np.zeros(self.state_dim, dtype=np.float32) for ticker in self.tickers}

        return next_obs, rewards, done, {}

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This file defines the multi-agent trading environment used in Phase 3.
# It extends the single-agent environment (environment.py) to support five
# agents acting simultaneously — one per stock ticker.
#
# Key difference from single-agent:
#   When multiple agents invest on the same day they all receive a competition
#   penalty (beta * number_of_other_investors). This simulates how crowded
#   trades reduce returns in real financial markets.
#
# Reward per agent: return - lambda*(1-ESG)*sigma - beta*competition_count*sigma
#
# Key class : MARLTradingEnv
# Used by   : train_marl.py, ablation_beta.py, compare_single_vs_marl.py
# =============================================================================