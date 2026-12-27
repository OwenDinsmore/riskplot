"""Operational-risk capital with the loss distribution approach.

Simulates ten years of loss events for two risk cells (recorded above a
20k collection threshold), fits frequency and severity, compares the compound
99.9% VaR by Panjer / FFT / Monte Carlo / single-loss approximation, puts a
bootstrap interval on the capital, aggregates the cells and cross-checks
against the Basel III SMA.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import oprisk as op  # noqa: E402

rng = np.random.default_rng(42)
H = 20_000
rows = []
for year in range(2015, 2025):
    # retail fraud: many small losses
    for v in op.LognormalSeverity(9.5, 1.6, H).rvs(rng.poisson(120), rng):
        rows.append((year, "retail_fraud", v))
    # execution errors: fewer losses with a Pareto-type tail
    n = rng.poisson(35)
    x = np.exp(rng.normal(10.5, 1.2, n)) + H
    big = rng.uniform(size=n) < 0.1
    x[big] = 2e5 + stats.genpareto.rvs(
        0.6, scale=1.5e5, size=big.sum(), random_state=rng
    )
    rows += [(year, "execution", v) for v in x]
events = pd.DataFrame(rows, columns=["year", "cell", "amount"])

cells = op.fit_cells(events, threshold=H, tail_quantile=0.85)
for name, model in cells.items():
    print(model.to_markdown())
    print(model.method_comparison(seed=0).round(3))
    cap = model.capital(n_boot=200, seed=0)
    lo, hi = cap["var_ci"]
    print(
        f"VaR 99.9% {cap['var']:,.0f}  (parameter bootstrap 95%: {lo:,.0f} - {hi:,.0f})\n"
    )

agg = op.aggregate_cells(cells, correlation=0.25, seed=0)
print(agg.summary())

annual = events.groupby("year")["amount"].sum()
print(op.sma_capital(12e9, annual_losses=annual))

fig, _ = op.oprisk_dashboard(cells["execution"])
fig.savefig("oprisk_dashboard.png", dpi=120)
fig, _ = op.cell_aggregation_plot(agg)
fig.savefig("oprisk_aggregation.png", dpi=120)
