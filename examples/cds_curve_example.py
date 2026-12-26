"""CDS curve example: bootstrap hazards, default probabilities and spread risk.

Run: python examples/cds_curve_example.py
"""

import matplotlib

matplotlib.use("Agg")

from riskplot.charts import cdscurve as cc  # noqa: E402

# Par CDS spreads (bp) for one issuer and a zero curve (continuous rates).
tenors = [0.5, 1, 2, 3, 5, 7, 10]
spreads = [45, 55, 75, 95, 125, 140, 150]
discount = cc.DiscountCurve([0.045, 0.043, 0.040, 0.039, 0.040, 0.041, 0.042], tenors)

curve = cc.bootstrap_hazard(tenors, spreads, recovery=0.4, discount=discount)
print(curve.quotes[["tenor", "hazard", "par_spread_bp", "survival", "arbitrage"]])
print(cc.default_probabilities(curve).round(4))

# A small book: long 5y protection at the 100bp standard coupon, short 10y.
book = [
    cc.CDSTrade(5, 100, notional=10e6, side="buy", name="5y buy"),
    cc.CDSTrade(10, 100, notional=5e6, side="sell", name="10y sell"),
]
report = cc.cds_risk(book, curve)
print(report.trades[["trade", "par_spread_bp", "upfront", "mtm", "cs01", "jtd"]])
print(report.bucketed_cs01.round(0))
print(report.summary().round(0))

# Standard-coupon quote conversion.
up = cc.spread_to_upfront(300, 100, 5, recovery=0.4, discount=0.04)
print(f"300bp running = {up:.2%} upfront on a 100bp coupon")

fig, report, scenarios = cc.cds_dashboard(book, curve)
fig.savefig("cds_curve_example.png", dpi=120)
print(scenarios.round(0))
