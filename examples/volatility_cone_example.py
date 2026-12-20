"""Volatility cone example: is volatility high or low for each horizon?

Simulates two years of calm daily returns followed by a short stress spell,
builds close-to-close and Yang-Zhang cones, and overlays hypothetical implied
volatilities.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp

rng = np.random.default_rng(42)
n_calm, n_stress, steps = 750, 30, 78
sigma = np.r_[np.full(n_calm, 0.009), np.full(n_stress, 0.025)]

# Intraday paths -> daily OHLC bars with small overnight gaps.
rows, last_close = [], 100.0
for s in sigma:
    open_ = last_close * np.exp(rng.normal(0, s * 0.3))
    path = open_ * np.exp(np.cumsum(rng.normal(0, s / np.sqrt(steps), steps)))
    path = np.r_[open_, path]
    rows.append((open_, path.max(), path.min(), path[-1]))
    last_close = path[-1]
ohlc = pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                    index=pd.bdate_range("2023-01-02", periods=len(rows)))

windows = (10, 21, 42, 63, 126, 252)
implied = {21: 0.30, 63: 0.24, 126: 0.21}
close_cone = rp.volatility_cone(ohlc["close"], windows=windows, kind="prices", implied=implied)
yz_cone = rp.volatility_cone(ohlc, windows=windows, estimator="yang_zhang", implied=implied)

pd.set_option("display.float_format", "{:.3f}".format)
print(close_cone[["q10", "q50", "q90", "current", "current_percentile", "implied_percentile",
                  "n_independent"]])

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
rp.volatility_cone_plot(close_cone, ax=axes[0])
rp.volatility_cone_plot(yz_cone, ax=axes[1])
fig.tight_layout()
fig.savefig("volatility_cone_example.png", dpi=120)
print("saved volatility_cone_example.png")
