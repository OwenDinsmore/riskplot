"""Volatility regimes: fit a two-regime Markov-switching model and chart it.

Run: python examples/volatility_regimes_example.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from riskplot.charts import regimes  # noqa: E402

idx = pd.bdate_range("2016-01-01", periods=2000)
sim = regimes.simulate_regimes(
    2000,
    means=[0.0005, -0.0008],
    sigmas=[0.007, 0.02],
    transition=[[0.985, 0.015], [0.04, 0.96]],
    random_state=42,
    index=idx,
)
returns = sim["returns"]

print(regimes.select_n_regimes(returns, 3, n_init=4))
fit = regimes.fit_regimes(returns)
print(fit.summary().round(4))
print("current regime:", fit.current_regime)
print("next-period 99% VaR/ES:", fit.mixture_var(0.99))
print(regimes.regime_episodes(fit, min_length=20).tail())

fig = regimes.regime_dashboard(fit)
fig.savefig("volatility_regimes_example.png", dpi=120)
print("saved volatility_regimes_example.png")
