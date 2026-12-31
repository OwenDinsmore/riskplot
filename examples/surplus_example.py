"""Surplus (asset-liability) risk for a pension plan.

Run: python examples/surplus_example.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from riskplot.charts import surplus as sp  # noqa: E402

names = ["equity", "credit", "long_bond", "cash"]
vol = np.array([0.16, 0.07, 0.11, 0.01])
corr = np.array(
    [
        [1.0, 0.5, 0.1, 0.0],
        [0.5, 1.0, 0.6, 0.1],
        [0.1, 0.6, 1.0, 0.1],
        [0.0, 0.1, 0.1, 1.0],
    ]
)
cov = np.outer(vol, vol) * corr
mean = np.array([0.07, 0.045, 0.04, 0.025])

# liability: 40 years of run-off benefits discounted at 4.5%
t = np.arange(1, 41, dtype=float)
liab = sp.liability_pv(100 * np.exp(-0.05 * t), t, 0.045)
print(
    f"liability PV {liab['pv']:.0f}, modified duration {liab['modified_duration']:.1f}"
)

liab_vol = 0.10
liab_cov = np.array([0.05, 0.6, 0.95, 0.0]) * vol * liab_vol
w = np.array([0.6, 0.15, 0.15, 0.10])
F = 0.9

risk = sp.surplus_risk(w, cov, liab_cov, liab_vol**2, F, names=names)
print(
    f"asset vol {risk['asset_vol']:.2%}, surplus vol {risk['surplus_vol']:.2%}, "
    f"liability beta {risk['liability_beta']:.2f}"
)
print(risk["contributions"].round(4))

hedge = sp.liability_hedging_portfolio(
    cov, liab_cov, liab_vol**2, F, long_only=True, names=names
)
print("minimum surplus risk portfolio:\n", hedge["weights"].round(3))

p = sp.funding_ratio_shortfall(F, 0.8, 5, 0.058, 0.11, 0.045, 0.10, 0.45)
print(f"P(funding ratio < 80% in 5y) = {p['probability']:.1%}")

fig = sp.surplus_dashboard(mean, cov, 0.045, liab_cov, liab_vol**2, w, F, names=names)
fig.savefig("surplus_dashboard.png", dpi=80)
