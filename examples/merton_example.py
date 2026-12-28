"""Structural credit risk with the Merton / KMV model.

Solves Hull's textbook example, then simulates a firm whose assets fall over
three years, runs the point-in-time rolling Merton estimator on its equity
and saves a dashboard and the classic KMV asset-distribution picture.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts import merton as mt  # noqa: E402

res = mt.solve_merton(E=3.0, sigma_E=0.80, D=10.0, r=0.05, T=1)
print(res.summary())  # V=12.4 sigma_V=21.23% risk-neutral PD 12.7%

rng = np.random.default_rng(11)
n = 3 * 252
drift = np.r_[np.full(n // 2, 0.06), np.full(n - n // 2, -0.25)] / 252
assets = 160 * np.exp(np.cumsum(drift + 0.25 / np.sqrt(252) * rng.standard_normal(n)))
dates = pd.bdate_range("2022-01-03", periods=n)
default_point = mt.kmv_default_point(short_term_debt=30.0, long_term_debt=50.0)
equity = pd.Series(0.0, index=dates)
equity[:] = [
    mt.merton_equity(v, 0.25, default_point, r=0.03).equity_value for v in assets
]

hist = mt.rolling_merton(equity, default_point, r=0.03, window=252, step=10)
print(hist[["asset_value", "asset_vol", "dd", "pd", "spread"]].iloc[::10].round(4))
print(mt.naive_dd(equity.iloc[-1], default_point, hist["equity_vol"].iloc[-1], -0.2))

fig, axes = mt.merton_dashboard(hist)
fig.savefig("merton_dashboard.png", dpi=120)
fig, ax = mt.asset_distribution_plot(res)
fig.savefig("merton_asset_distribution.png", dpi=120)
fig, ax = mt.pd_sensitivity_heatmap()
fig.savefig("merton_pd_heatmap.png", dpi=120)
