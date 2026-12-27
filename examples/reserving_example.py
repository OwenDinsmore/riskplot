"""Loss reserving from a claims triangle.

Fits the chain ladder to the Taylor-Ashe triangle (Mack 1993), prints the
reserve with Mack standard errors, runs the ODP bootstrap for a full
predictive distribution, compares Bornhuetter-Ferguson reserves from an
expected loss ratio, checks the chain-ladder assumptions and saves a
dashboard.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from riskplot.charts import reserving as rv  # noqa: E402

tri = rv.taylor_ashe()  # cumulative incurred claims, 10 accident years

cl = rv.chain_ladder(tri)
print(cl.to_markdown())  # total reserve 18.68m, Mack SE 2.45m (CV 13.1%)

boot = rv.bootstrap_odp(tri, n_sims=5000, seed=0)
print(boot.summary().loc["Total"].round(0))  # mean, SD, 75%/95%/99.5% quantiles

premium = np.full(10, 8_000_000.0)
bf = rv.bornhuetter_ferguson(tri, premium=premium, elr=0.65)
print(bf[["pct_reported", "bf_reserve", "cl_reserve"]].round(0))

print(rv.development_correlation_test(tri))
print({k: v for k, v in rv.calendar_year_test(tri).items() if k != "diagonals"})

fig, axes = rv.reserving_dashboard(tri, n_sims=2000, bf=bf)
fig.savefig("reserving_dashboard.png", dpi=120)
fig, axes = rv.residual_plot(tri)
fig.savefig("reserving_residuals.png", dpi=120)
