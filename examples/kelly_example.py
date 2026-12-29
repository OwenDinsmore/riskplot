"""Kelly sizing example: growth-optimal leverage, its uncertainty and drawdowns.

Run: python examples/kelly_example.py  (writes kelly_dashboard.png)
"""

import numpy as np
import pandas as pd

from riskplot.charts import kelly as kl

rng = np.random.default_rng(42)
idx = pd.bdate_range("2012-01-01", periods=3000)
# daily strategy returns: ~12% a year, ~16% vol, fat tails
rets = pd.Series(
    0.0005 + 0.01 * rng.standard_t(5, len(idx)) / np.sqrt(5 / 3), index=idx
)

print("Discrete bet (60% to win even money):", kl.kelly_bet(0.6, 1.0))

res = kl.kelly_fraction(rets, n_boot=500)
print("\nKelly fraction with 90% block-bootstrap CI:")
print(res.summary().round(6))

adj = kl.estimation_adjusted(rets)
print(f"\nKelly multiple after estimation error: c* = {adj['c_star']:.2f}")

print("\nP(wealth ever halves) by Kelly multiple:")
for c in (0.25, 0.5, 1.0, 1.5):
    print(f"  {c:>4}x: {kl.prob_ever_below(0.5, c):.1%}")

print("\nOne-year bootstrap wealth outcomes:")
print(kl.simulate_wealth(rets, horizon=252, n_paths=2000).round(4).to_string())

roll = kl.rolling_kelly(rets, window=500, fraction=0.5, max_leverage=3, shrink=True)
print("\nPoint-in-time half Kelly vs buy-and-hold:")
print(roll.attrs["summary"].round(5).to_string())

fig = kl.kelly_dashboard(rets, window=500)
fig.savefig("kelly_dashboard.png", dpi=120)
print("\nSaved kelly_dashboard.png")
