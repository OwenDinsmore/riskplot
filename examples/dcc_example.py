"""DCC-GARCH dynamic conditional correlation example.

Simulates three assets whose correlations move over time, fits DCC(1,1),
tests it against constant correlation, compares it with EWMA and rolling
correlations on a point-in-time basis, forecasts a 10-day portfolio
volatility and saves a dashboard.

Run:  python examples/dcc_example.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts import dcc  # noqa: E402

rbar = np.array([[1.0, 0.6, 0.2], [0.6, 1.0, 0.3], [0.2, 0.3, 1.0]])
returns, _ = dcc.simulate_dcc(
    2500, rbar, a=0.04, b=0.93, seed=42, columns=["equities", "credit", "rates"]
)
returns.index = pd.bdate_range("2016-01-04", periods=len(returns))

result = dcc.dcc_fit(returns, n_boot=49, seed=0)
print(result.to_markdown())

pit = dcc.dcc_point_in_time(returns, min_train=750, refit_every=250)
print("\nPoint-in-time refits:\n", pit.params[["train_rows", "a", "b"]].round(4))

table = dcc.compare_correlation_models(result, pit=pit, weights=[0.6, 0.3, 0.1])
print("\nOne-step-ahead correlation model comparison:\n", table.round(4))

fc = result.forecast(horizon=10, weights=[0.6, 0.3, 0.1])
print(f"\n10-day portfolio volatility forecast: {fc['horizon_portfolio_vol']:.3f}")

fig, _ = dcc.dcc_dashboard(result, pit=pit, weights=[0.6, 0.3, 0.1])
fig.savefig("dcc_dashboard.png", dpi=120)
print("saved dcc_dashboard.png")
