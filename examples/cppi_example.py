"""CPPI / TIPP portfolio insurance example: floors, multipliers and gap risk.

Run: python examples/cppi_example.py  (writes cppi_dashboard.png)
"""

import numpy as np
import pandas as pd

from riskplot.charts import cppi as cp

rng = np.random.default_rng(11)
idx = pd.bdate_range("2014-01-01", periods=2500)
# daily equity returns: ~3% a year, ~18% vol, fat tails, one crash day
z = rng.standard_t(3, len(idx)) / np.sqrt(3)
rets = pd.Series(0.0001 + 0.011 * z, index=idx)
rets.iloc[1500] = -0.22

bt = cp.cppi_backtest(rets, multiplier=5, floor=0.9, cost_bps=5)
print("CPPI m=5, 90% floor vs buy-and-hold:")
print(bt.attrs["summary"].T.to_string())

tipp = cp.cppi_backtest(rets, multiplier=5, floor=0.8, tipp=0.85, cost_bps=5)
print(
    f"\nTIPP 85% of peak: final floor {tipp['floor'].iloc[-1]:.3f}, "
    f"breaches {int(tipp['breach'].sum())}"
)

sigma = rets.std() * np.sqrt(252)
print(f"\nLognormal daily gap risk at sigma={sigma:.1%}:")
print(cp.gap_risk([3, 5, 8, 12, 20], sigma).to_string())

emp = cp.empirical_gap_frequency(rets, [3, 5, 8, 12, 20])
print("\nObserved gap frequency (fat tails beat the lognormal):")
print(emp.to_string())
print(f"Worst day survives m < {emp.attrs['max_safe_multiplier']:.2f}")

print("\nOne-year bootstrap outcomes by multiplier:")
print(cp.multiplier_sweep(rets, floor=0.8, n_paths=1000).round(4).to_string())

fig = cp.cppi_dashboard(rets, multiplier=5, floor=0.8, tipp=0.85)
fig.savefig("cppi_dashboard.png", dpi=120)
print("\nSaved cppi_dashboard.png")
