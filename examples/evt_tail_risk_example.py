"""Extreme value (peaks-over-threshold) tail risk on simulated fat-tailed returns."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from riskplot.charts import evt

rng = np.random.default_rng(42)
# ~10 years of daily returns with Student-t(3) shocks (true tail index 1/3)
returns = 0.01 * stats.t.rvs(3, size=2520, random_state=rng) / np.sqrt(3)

u = evt.suggest_threshold(returns, losses=False)
fit = evt.fit_gpd(returns, losses=False, threshold=u)
print(fit.summary())
print(evt.tail_risk_table(returns, losses=False, fit=fit).round(4))
print("99.9% VaR 95% CI:", np.round(fit.var_ci(0.999), 4))
print("Loss exceeded once per 10 years:", round(fit.return_level(2520), 4))

fig, _ = evt.evt_dashboard(returns, losses=False, threshold=u)
fig.savefig("evt_tail_risk_example.png", dpi=120, bbox_inches="tight")
plt.close(fig)
