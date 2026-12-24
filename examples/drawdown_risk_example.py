"""Drawdown risk: episodes, scorecard and simulated max-drawdown distribution."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts import drawdowns

rng = np.random.default_rng(42)
idx = pd.bdate_range("2016-01-01", periods=2520)
# ~10 years of daily returns with a volatility regime (calm / stressed)
vol = np.where(rng.random(2520).cumsum() % 400 < 60, 0.016, 0.008)
returns = pd.Series(0.0004 + rng.normal(0.0, 1.0, 2520) * vol, index=idx, name="fund")

print(drawdowns.drawdown_stats(returns).round(4))
print(drawdowns.drawdown_episodes(returns, top_n=5))

sim = drawdowns.simulate_drawdowns(returns, horizon=252, seed=0)
print(sim.summary(limits=(0.1, 0.2)).round(4))
print("20% limit breach probability (95% MC CI):", sim.prob_exceeds_ci(0.2))

fig, _ = drawdowns.drawdown_dashboard(returns, horizon=252, limit=0.2, seed=0)
fig.savefig("drawdown_risk_example.png", dpi=120, bbox_inches="tight")
plt.close(fig)
