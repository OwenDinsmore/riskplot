"""Futures term-structure risk on a simulated Schwartz one-factor market.

Run: python examples/futurescurve_example.py  (writes futurescurve_dashboard.png)
"""

from riskplot.charts import futurescurve as FC

# Long panel of daily settlements: date, expiry, price (12 monthly contracts)
panel = FC.simulate_schwartz(n_days=756, kappa=1.5, sigma=0.35, lam=0.05, seed=1)

carry = FC.carry(panel, min_days=5)  # annualised F1/F2 roll yield
print(carry["state"].value_counts(normalize=True).round(2))

rolled = FC.rolled_returns(panel, roll_days=5)  # exact curve-move + roll-down split
print(FC.decomposition_summary(rolled).round(3))

sam = FC.samuelson(panel, bins=8)  # vol by maturity, exponential decay fit
print({k: round(v, 3) for k, v in sam["fit"].items() if k != "se"})

cm = FC.constant_maturity(panel, (1 / 12, 0.25, 0.5, 0.75)).dropna()
print(FC.curve_pca(cm)["explained"].round(4))
print(FC.spread_risk(cm, 1 / 12, 0.75)["table"].round(4))

fig = FC.futures_dashboard(panel)
fig.savefig("futurescurve_dashboard.png", dpi=120)
