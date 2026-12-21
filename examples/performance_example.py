"""Performance ratios, probabilistic and deflated Sharpe ratios.

Simulates 40 backtested strategy variants (one with a modest real edge) and shows
why the best backtest's Sharpe ratio needs deflating (with this seed the
best backtest is a lucky noise variant, not the one with the edge).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts.performance import (
    deflated_sharpe_ratio,
    performance_metrics,
    performance_scorecard_plot,
    rolling_ratio_plot,
    sharpe_confidence_plot,
)

rng = np.random.default_rng(42)
idx = pd.bdate_range("2021-01-01", periods=756)
variants = pd.DataFrame(
    rng.standard_t(5, (756, 40)) * 0.008,
    index=idx,
    columns=[f"variant_{i:02d}" for i in range(40)],
)
variants["variant_07"] += 0.0008  # the only real edge
market = pd.Series(rng.normal(0.0004, 0.011, 756), index=idx, name="market")

res = deflated_sharpe_ratio(variants)
print(res.summary())

top = res.sharpe_by_trial.nlargest(8).index
metrics = performance_metrics(variants[top], benchmark=market, risk_free=0.03)
print(metrics[["sharpe", "sharpe_lo", "sharpe_hi", "psr", "sortino", "calmar"]])

sharpe_confidence_plot(variants, deflate=True)
rolling_ratio_plot(variants["variant_07"], window=252)
performance_scorecard_plot(metrics)
plt.show()
