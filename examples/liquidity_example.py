"""Liquidity risk example: spread estimators, liquidation profile and LVaR.

Run from the repository root::

    python examples/liquidity_example.py

Writes ``liquidity_dashboard.png`` to the current directory.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts.liquidity import (  # noqa: E402
    amihud_illiquidity,
    corwin_schultz_spread,
    liquidation_schedule,
    liquidity_adjusted_var,
    liquidity_dashboard,
    roll_spread,
    spread_statistics,
)

rng = np.random.default_rng(42)
dates = pd.bdate_range("2025-01-01", periods=500)

# Synthetic small-cap: random-walk mid with a 100 bp bid-ask bounce in closes
# and intraday highs/lows that straddle the spread.
mid = 20 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
close = pd.Series(mid * (1 + rng.choice([-1, 1], len(dates)) * 0.005), dates)
rng_hl = np.abs(rng.normal(0, 0.006, len(dates)))
high = pd.Series(mid * (1 + rng_hl + 0.005), dates)
low = pd.Series(mid * (1 - rng_hl - 0.005), dates)
volume = pd.Series(rng.lognormal(np.log(2e6), 0.4, len(dates)), dates)

returns = close.pct_change()
print(f"Amihud illiquidity (per $1m): {amihud_illiquidity(returns, volume):.4f}")
print(f"Roll spread:            {roll_spread(close) * 1e4:6.1f} bp")
print(f"Corwin-Schultz spread:  {corwin_schultz_spread(high, low) * 1e4:6.1f} bp")

cs_roll = corwin_schultz_spread(high, low, window=60)
roll_roll = roll_spread(close, window=60)
stats = spread_statistics(cs_roll.dropna())

positions = pd.Series(
    {"MegaCap": 20e6, "LargeCap": 10e6, "MidCap": 6e6, "SmallCap": 3e6, "MicroCap": 1e6}
)
adv = pd.Series(
    {"MegaCap": 2e9, "LargeCap": 3e8, "MidCap": 4e7, "SmallCap": 6e6, "MicroCap": 5e5}
)
spread = pd.Series(
    {
        "MegaCap": 0.0002,
        "LargeCap": 0.0005,
        "MidCap": 0.0015,
        "SmallCap": 0.004,
        "MicroCap": 0.01,
    }
)
vol = pd.Series(
    {
        "MegaCap": 0.012,
        "LargeCap": 0.015,
        "MidCap": 0.02,
        "SmallCap": 0.025,
        "MicroCap": 0.035,
    }
)

sched = liquidation_schedule(
    positions, adv, participation=0.1, spread=spread, volatility=vol
)
print(sched.positions[["days_to_liquidate", "days", "cost_bp"]].round(2))
print(f"50% cash by day {sched.days_to_fraction(0.5)}, 100% by day {sched.horizon}")

lvar = liquidity_adjusted_var(
    positions,
    vol,
    spread,
    spread * float(stats["spread_std"].iloc[0] / stats["spread_mean"].iloc[0]),
    alpha=0.99,
    liquidation_days=sched.positions["days"],
)
print(lvar[["var", "col", "lvar"]].round(0))
print(lvar["liquidity_share"].round(3))

fig, _ = liquidity_dashboard(
    sched, lvar, {"Corwin-Schultz (60d)": cs_roll, "Roll (60d)": roll_roll}
)
fig.savefig("liquidity_dashboard.png", dpi=120)
print("wrote liquidity_dashboard.png")
