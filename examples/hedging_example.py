"""Hedge ratios and hedge effectiveness.

Simulates a jet-fuel exposure cross-hedged with heating-oil futures whose
relationship shifts mid-sample, estimates the minimum-variance hedge ratio
(with Newey-West errors for overlapping weekly changes), splits hedged risk
into basis risk and hedge-ratio mismatch, sizes the futures position (with
and without tailing), compares static vs point-in-time hedges out of sample,
runs the dollar-offset and regression effectiveness tests and saves a
dashboard.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts import hedging as hg  # noqa: E402

rng = np.random.default_rng(42)
n = 750
idx = pd.bdate_range("2022-01-03", periods=n)
dF = rng.normal(0, 0.03, n)
beta = np.where(np.arange(n) < 400, 0.75, 0.95)  # cross-hedge drifts
dS = beta * dF + rng.normal(0, 0.008, n)
fut = pd.Series(2.0 + np.cumsum(dF), index=idx, name="heating_oil")
spot = pd.Series(1.9 + np.cumsum(dS), index=idx, name="jet_fuel")

# Weekly (5-day) overlapping changes need HAC standard errors.
ds = hg.price_changes(spot, horizon=5, overlapping=True)
df = hg.price_changes(fut, horizon=5, overlapping=True)
res = hg.hedge_ratio(ds, df, hac_lags=4)
print(res.to_markdown())

print(hg.variance_decomposition(ds, df, h=1.0).round(6))
print(hg.basis_summary(spot, fut).round(4))

gallons, contract = 2_000_000, 42_000
print("contracts:", hg.optimal_contracts(res.h, gallons, contract))
print(
    "tailed contracts:",
    hg.optimal_contracts(
        res.h,
        gallons,
        contract,
        spot_price=spot.iloc[-1],
        futures_price=fut.iloc[-1],
        tailing=True,
    ),
)

d1s, d1f = spot.diff().dropna(), fut.diff().dropna()
print(hg.compare_hedges(d1s, d1f, window=120).round(4))

# Hedge accounting: designated hedge = -N contracts' P&L vs the exposure's.
item = (
    -gallons * d1s.resample("ME").sum()
)  # short jet fuel need: loses when price rises
deriv = res.h * gallons * d1f.resample("ME").sum()
print(hg.dollar_offset_test(item, deriv).to_markdown())
print(hg.regression_effectiveness_test(item, deriv).to_markdown())

fig, axes = hg.hedging_dashboard(d1s, d1f, window=120)
fig.savefig("hedging_dashboard.png", dpi=120)
print("saved hedging_dashboard.png")
