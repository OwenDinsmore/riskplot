"""Mortgage prepayment risk for a 30-year pass-through pool.

Run: python examples/prepayment_example.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from riskplot.charts import prepayment as pp  # noqa: E402

# $100m pool: 6.5% note rate, 6.0% pass-through, 357 months left, 3 months old
balance, note, pt, term, age = 100e6, 0.065, 0.06, 357, 3

for speed in (0, 100, 200, 400):
    cf = pp.pool_cashflows(
        balance, note, term, psa=speed, pass_through_rate=pt, age=age
    )
    a = pp.pool_analytics(cf, yield_=0.06)
    print(
        f"{speed:>3} PSA: WAL {a['wal']:.1f}y, static duration {a['modified_duration']:.2f}"
    )

# rate-dependent speeds: market mortgage rate 6.0% -> 50bp refinancing incentive
eff = pp.effective_duration(
    balance, note, term, 0.06, 0.06, pass_through_rate=pt, age=age
)
print(
    f"effective duration {eff['duration']:.2f} (no-prepay bond {eff['bond_duration']:.2f}), "
    f"effective convexity {eff['convexity']:.0f}, base CPR {eff['cpr']:.1%}"
)

# estimate speeds from observed pool balances and fit an S-curve
rng = np.random.default_rng(7)
incentive = rng.uniform(-0.015, 0.03, 120)
observed = pp.refi_cpr(incentive, base=0.05, max_cpr=0.5, midpoint=0.01, slope=300)
observed = np.clip(observed + rng.normal(0, 0.02, incentive.size), 0, 1)
fit = pp.fit_refi_curve(incentive, observed)
print("fitted S-curve:\n", fit["params"].round(4))

fig = pp.prepayment_dashboard(
    balance,
    note,
    term,
    0.06,
    0.06,
    pass_through_rate=pt,
    age=age,
    curve=fit["params"].to_dict(),
)
fig.savefig("prepayment_dashboard.png", dpi=80)
