"""Interest-rate risk of a small bank-style book: bonds vs deposits.

Run: python examples/raterisk_example.py  (writes raterisk_*.png)
"""

import numpy as np
import pandas as pd

from riskplot.charts import raterisk as rr

curve = rr.ZeroCurve(
    [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
    [0.043, 0.042, 0.040, 0.038, 0.037, 0.037, 0.038, 0.040, 0.044, 0.045],
)
book = [
    dict(name="UST 2y", face=3e6, coupon=0.04, maturity=1.9),
    dict(name="UST 10y", face=4e6, coupon=0.0425, maturity=9.4),
    dict(name="Strip 30y", face=2e6, maturity=29.5, freq=1),
    dict(name="Term deposits", face=-6e6, coupon=0.03, maturity=1.5, freq=4),
    dict(name="Bank bond", face=-1.5e6, coupon=0.05, maturity=5.0),
]

print(rr.bond_analytics([b for b in book if b["face"] > 0], curve).round(4))
print(rr.rate_sensitivities(book, curve).round(2))
print(rr.key_rate_dv01(book, curve, by_position=True).round(0))
res = rr.scenario_pnl(book, curve)
print(res.round(0))
print("worst IRRBB scenario:", res.attrs["worst"])

# Synthetic daily curve changes (bp) for PCA and historical VaR
rng = np.random.default_rng(7)
tenors = np.array([0.5, 1, 2, 5, 10, 30])
n = 750
changes = pd.DataFrame(
    rng.normal(0, 5, (n, 1)) * np.ones(tenors.size)
    + rng.normal(0, 2, (n, 1)) * np.log(tenors / 3)
    + rng.normal(0, 1, (n, 1)) * np.where((tenors > 1) & (tenors < 10), 1, -0.5)
    + rng.normal(0, 0.3, (n, tenors.size)),
    index=pd.bdate_range("2023-01-02", periods=n),
    columns=tenors,
)
pca = rr.curve_pca(changes)
print(rr.pca_exposure(book, curve, pca).round(0))
hv = rr.historical_var(book, curve, changes, alpha=0.99, horizon_scale=np.sqrt(10))
print(f"10-day 99% VaR {hv['var']:,.0f}, ES {hv['es']:,.0f}")

rr.rate_risk_dashboard(book, curve).savefig("raterisk_dashboard.png", dpi=120)
fig, _ = rr.pca_loadings_plot(pca)
fig.savefig("raterisk_pca.png", dpi=120)
