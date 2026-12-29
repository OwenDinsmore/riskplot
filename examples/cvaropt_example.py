"""Mean-CVaR portfolio optimisation with riskplot.charts.cvaropt.

Four simulated daily strategies: equities, bonds, a trend sleeve and a
short-volatility carry sleeve that earns a steady premium but crashes about
twice a year.  The carry sleeve has the lowest volatility, so minimum variance
loads up on it; minimum CVaR sees the crashes and holds much less.
"""

import numpy as np
import pandas as pd

from riskplot.charts import cvaropt as co

rng = np.random.default_rng(7)
t = 2000
idx = pd.bdate_range("2019-01-01", periods=t)
equity = rng.standard_t(4, t) * 0.010 / np.sqrt(2) + 0.0004
bonds = rng.normal(0.00015, 0.004, t) - 0.25 * (equity - 0.0004)
trend = rng.normal(0.0002, 0.008, t)
crash = rng.random(t) < 2 / 252
carry = np.where(crash, rng.normal(-0.06, 0.02, t), rng.normal(0.0009, 0.003, t))
returns = pd.DataFrame(
    {"equity": equity, "bonds": bonds, "trend": trend, "short_vol": carry}, index=idx
)

alpha = 0.975
mc = co.min_cvar_portfolio(returns, alpha=alpha, upper=0.6)
mv = co.min_variance_portfolio(returns, alpha=alpha, upper=0.6)
print(mc.to_markdown())
print(mv.to_markdown())
print(
    co.compare_portfolios(
        returns, {"min_cvar": mc, "min_variance": mv, "equal": np.full(4, 0.25)}, alpha
    ).round(5)
)

front = co.cvar_frontier(returns, alpha=alpha, upper=0.6, n_points=10)
print(front[front.method == "min_variance"][["target", "cvar", "cvar_gap"]].round(5))

bt = co.backtest_cvar(returns, window=500, step=21, alpha=alpha, upper=0.6, seed=1)
print(bt.to_markdown())

st = co.weight_stability(returns, alpha=alpha, upper=0.6, n_boot=100, seed=1)
print(st.summary.round(3))
print(f"CVaR penalty of resampled optima: {st.cvar_penalty:.5f}")

fig, axes = co.cvaropt_dashboard(returns, alpha=alpha, window=500, upper=0.6)
fig.savefig("cvaropt_dashboard.png", dpi=120)
print("saved cvaropt_dashboard.png")
