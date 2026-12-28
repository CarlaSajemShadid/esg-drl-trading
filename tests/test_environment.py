"""
Hand-calculated checks of the environments, the DQN target, the metrics and the
leak checks. Run:  python -m unittest discover tests
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import check_leak                                    # noqa: E402
import prepare_data                                  # noqa: E402
from dqn_agent import DQNAgent                       # noqa: E402
from environment import ESGTradingEnv, FEATURE_COLS  # noqa: E402
from marl_environment import MARLTradingEnv          # noqa: E402
from train import compute_metrics                    # noqa: E402


def frame(trade, esg, ticker="AAA"):
    n = len(trade)
    df = pd.DataFrame({c: np.arange(n, dtype=float) + 10 * i
                       for i, c in enumerate(FEATURE_COLS)})
    df["esg_score"] = esg
    df["trade_return"] = trade
    df["daily_return"] = 99.0          # must never reach the reward
    df["date"] = pd.date_range("2024-01-01", periods=n)
    df["ticker"] = ticker
    return df


class SingleAgent(unittest.TestCase):
    def setUp(self):
        self.df = frame([0.01, -0.02, 0.03], [0.8, 0.5, 0.5])
        self.env = ESGTradingEnv(self.df, lam=0.05, sigma=0.04)

    def test_rewards_state_and_terminal(self):
        s0 = self.env.reset()
        np.testing.assert_allclose(s0, [0, 10, 20, 30, 40, 0.8])
        # invest: 0.01 - 0.05 * (1 - 0.8) * 0.04 = 0.0096
        s1, r, done, _ = self.env.step(1)
        self.assertAlmostEqual(r, 0.0096)
        self.assertFalse(done)
        np.testing.assert_allclose(s1, [1, 11, 21, 31, 41, 0.5])
        # skip earns exactly 0, even on a losing day
        _, r, done, _ = self.env.step(0)
        self.assertEqual(r, 0.0)
        self.assertFalse(done)
        # invest: 0.03 - 0.05 * 0.5 * 0.04 = 0.029, and this is the last day
        s_end, r, done, _ = self.env.step(1)
        self.assertAlmostEqual(r, 0.029)
        self.assertTrue(done)
        np.testing.assert_array_equal(s_end, np.zeros(6))

    def test_hidden_esg_still_penalised(self):
        cols = [c for c in FEATURE_COLS if c != "esg_score"]
        env = ESGTradingEnv(self.df, lam=0.05, sigma=0.04, feature_cols=cols)
        self.assertEqual(len(env.reset()), 5)
        self.assertAlmostEqual(env.step(1)[1], 0.0096)

    def test_transition_does_not_depend_on_action(self):
        self.env.reset(); a = self.env.step(0)[0]
        self.env.reset(); b = self.env.step(1)[0]
        np.testing.assert_array_equal(a, b)


class MultiAgent(unittest.TestCase):
    def test_crowding_penalty(self):
        data = {t: frame([0.01, 0.01], [0.5, 0.5], t) for t in "ABC"}
        env = MARLTradingEnv(data, lam=0.05, beta=0.1, sigmas={t: 0.04 for t in "ABC"})
        env.reset()
        _, r, done, _ = env.step({"A": 1, "B": 1, "C": 0})
        # 0.01 - 0.05*0.5*0.04 - 0.1*1*0.04 = 0.005  (one OTHER agent invests)
        self.assertAlmostEqual(r["A"], 0.005)
        self.assertAlmostEqual(r["B"], 0.005)
        self.assertEqual(r["C"], 0.0)
        self.assertFalse(done)
        _, r, done, _ = env.step({"A": 1, "B": 0, "C": 0})
        self.assertAlmostEqual(r["A"], 0.009)
        self.assertTrue(done)


class DQNTarget(unittest.TestCase):
    def loss(self, done, gamma):
        """One update where online Q = 0 and target Q = 10 for every action."""
        torch.manual_seed(0)
        agent = DQNAgent(2, 2, gamma=gamma, batch_size=4)
        for net, bias in ((agent.online, 0.0), (agent.target, 10.0)):
            for p in net.parameters():
                torch.nn.init.zeros_(p)
            torch.nn.init.constant_(net.net[-1].bias, bias)
        for _ in range(4):
            agent.push(np.zeros(2), 1, 1.0, np.zeros(2), done)
        return agent.learn()

    def test_bootstrap_masked_at_terminal(self):
        self.assertAlmostEqual(self.loss(True, 0.5), 1.0, places=5)    # target = 1
        self.assertAlmostEqual(self.loss(False, 0.5), 36.0, places=4)  # target = 1 + 0.5*10

    def test_gamma_zero_is_immediate_reward(self):
        self.assertAlmostEqual(self.loss(False, 0.0), 1.0, places=5)


class Metrics(unittest.TestCase):
    def test_hand_calculated(self):
        # wealth 1 -> 0.9 -> 0.9 (cash) -> 0.99
        h = [dict(action=a, reward=0.0, esg_score=0.7, fin_return=r)
             for a, r in [(1, -0.10), (0, 0.50), (1, 0.10)]]
        m = compute_metrics(h, 0.0)
        self.assertAlmostEqual(m["cumulative_return"], -0.01)
        self.assertAlmostEqual(m["mdd"], 0.10)        # day-1 loss counted
        self.assertEqual(m["turnover"], 3)            # 0->1->0->1
        self.assertAlmostEqual(m["invest_rate"], 2 / 3, places=4)

    def test_never_invested_is_undefined(self):
        m = compute_metrics([dict(action=0, reward=0.0, esg_score=0.7, fin_return=0.1)] * 3, 0.0)
        self.assertTrue(np.isnan(m["avg_esg_invested"]))
        self.assertTrue(np.isnan(m["sharpe_ann"]))


class DataPreparation(unittest.TestCase):
    def prices(self, n=40):
        rng = np.random.default_rng(0)
        return pd.concat([pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=n), "ticker": t,
            "open": p * np.cumprod(1 + rng.normal(0, .01, n)),
            "close": p * np.cumprod(1 + rng.normal(0, .01, n)),
            "volume": rng.integers(1000, 2000, n)}) for t, p in (("A", 100.), ("B", 5.))],
            ignore_index=True)

    def test_trade_return_and_ticker_boundary(self):
        df = prepare_data.add_trade_return(pd.DataFrame({
            "date": list(pd.date_range("2024-01-01", periods=3)) * 2,
            "ticker": ["A"] * 3 + ["B"] * 3,
            "open": [10., 11., 22., 100., 50., 75.], "close": [1.] * 6}))
        np.testing.assert_allclose(df["trade_return"], [0.1, 1.0, np.nan, -0.5, 0.5, np.nan])

    def test_leak_check_passes_clean_and_catches_leak(self):
        raw = self.prices()
        df = prepare_data.build_features(prepare_data.add_trade_return(raw)).dropna().reset_index(drop=True)
        fails = []
        self.assertGreater(check_leak.check_features_from_raw(df, raw, fails), 0)
        check_leak.check_trade_return(df, raw, "next_open", fails)
        self.assertEqual(fails, [])
        leaky = df.assign(daily_return_lag1=df["daily_return"])   # same-day return
        check_leak.check_features_from_raw(leaky, raw, fails)
        self.assertGreater(len(fails), 0)

    def test_esg_check_catches_backfill(self):
        esg = pd.DataFrame({"ticker": "A", "date": pd.to_datetime(["2023-12-31", "2024-12-31"]),
                            "esg_score": [0.5, 0.6]})
        day = lambda d, s: pd.DataFrame({"ticker": ["A"], "date": pd.to_datetime([d]), "esg_score": [s]})
        for d, s, ok in [("2024-06-03", 0.5, True), ("2023-06-01", 0.5, False),
                         ("2024-06-03", 0.6, False), ("2024-12-31", 0.5, True),
                         ("2024-12-31", 0.6, False)]:
            fails = []
            check_leak.check_esg_dates(day(d, s), esg, 0, fails)
            self.assertEqual(not fails, ok, (d, s))


if __name__ == "__main__":
    unittest.main()
