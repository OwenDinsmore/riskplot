"""Pairs trading / cointegration spread risk on a simulated pair."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts import pairs as pr  # noqa: E402

rng = np.random.default_rng(7)
n = 1500
idx = pd.bdate_range("2019-01-01", periods=n)
lx = np.log(50) + np.cumsum(rng.normal(0, 0.01, n))
spread = np.zeros(n)
for t in range(1, n):
    spread[t] = 0.95 * spread[t - 1] + rng.normal(0, 0.01)
prices = pd.DataFrame(
    {
        "A": np.exp(0.2 + 0.8 * lx + spread),
        "B": np.exp(lx),
        "C": 40 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        "D": 60 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
    },
    index=idx,
)

print(pr.screen_pairs(prices, n_sim=999, seed=0))
eg = pr.engle_granger(prices["A"], prices["B"], log=True, n_sim=999, seed=0)
print(eg.summary())

stab = pr.cointegration_stability(prices["A"], prices["B"], window=250, log=True)
bt = pr.backtest_pairs(
    prices["A"],
    prices["B"],
    lookback=250,
    max_holding=3 * eg.half_life.half_life,
    cost_bps=5,
)
print(bt.summary)
print(bt.trades.head())
pr.pairs_dashboard(bt, stab).savefig("pairs_dashboard.png", dpi=110)
