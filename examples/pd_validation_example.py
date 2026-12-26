"""PD model validation example: calibration, discrimination, stability.

Run: python examples/pd_validation_example.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from riskplot.charts import pdvalidation as pv  # noqa: E402

rng = np.random.default_rng(42)

# Two annual cohorts of a rating system.  In 2026 the PDs are understated by
# ~40% (a downturn the model has not caught) and the book drifts riskier.
cohorts = []
for year, shift, stress in ((2025, 0.0, 1.0), (2026, 0.4, 1.4)):
    n = 15_000
    pd_ = np.exp(rng.normal(np.log(0.008) + shift, 1.1, n)).clip(0.0003, 0.5)
    default = (rng.random(n) < (pd_ * stress).clip(0, 1)).astype(int)
    cohorts.append((pd_, default, np.full(n, year)))
pd_, default, year = (np.concatenate(x) for x in zip(*cohorts, strict=True))

v = pv.PDValidation(pd_, default, period=year, auc_initial=0.80, rho=0.12)
print(
    v.calibration[
        ["n", "defaults", "pd", "odr", "p_binomial", "p_vasicek", "traffic_light"]
    ].round(4)
)
print(v.tests)
print(v.stability)
print(v.to_markdown())

fig = v.plot()
fig.savefig("pd_validation_dashboard.png", dpi=120)
print("saved pd_validation_dashboard.png")
