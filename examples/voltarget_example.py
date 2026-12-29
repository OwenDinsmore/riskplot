"""Volatility targeting on a simulated calm/turbulent return stream."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts import voltarget as vt

rng = np.random.default_rng(7)
t = 3000
state = np.zeros(t, dtype=int)
for i in range(1, t):
    stay = 0.99 if state[i - 1] == 0 else 0.97
    state[i] = state[i - 1] if rng.random() < stay else 1 - state[i - 1]
vol = np.where(state == 0, 0.006, 0.025)
returns = pd.Series(
    0.0004 + vol * rng.standard_normal(t),
    index=pd.bdate_range("2014-01-01", periods=t),
)

result = vt.vol_target(
    returns, target_vol=0.10, halflife=10, max_leverage=3, band=0.1, cost_bps=5
)
print(pd.Series(result.summary()).round(3))
print(vt.bias_statistic(result))
table, tracking = vt.tracking_table(result)
print(table.round(3))
print(tracking)
comparison = vt.compare_scaling(result)
print(comparison["table"].round(3))
print(comparison["sharpe_diff"])
print(comparison["spanning"])
sweep = vt.target_sweep(returns, halflives=(5, 10, 20, 40, 80), max_leverage=3)
print(sweep.round(3))

fig = vt.voltarget_dashboard(result, sweep=sweep)
fig.savefig("voltarget_dashboard.png", dpi=120)
plt.close(fig)
