"""Returns-based style analysis (Sharpe 1992).

Simulates a fund that drifts from large-cap value into small caps over ten
years while adding a little selection alpha, then recovers its style mix from
returns alone: a single fit with bootstrap intervals, rolling style drift and
the out-of-sample selection return.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts.style import (
    rolling_style,
    rolling_style_plot,
    style_analysis,
    style_fit_plot,
    style_weights_plot,
)

rng = np.random.default_rng(7)
idx = pd.date_range("2015-01-31", periods=120, freq="ME")
styles = pd.DataFrame(
    rng.multivariate_normal(
        [0.007, 0.008, 0.009, 0.002],
        np.diag([0.04, 0.045, 0.055, 0.004]) ** 2,
        size=120,
    ),
    index=idx,
    columns=["large value", "large growth", "small cap", "t-bills"],
)
t = np.linspace(0, 1, 120)[:, None]
mix = (1 - t) * np.array([0.7, 0.2, 0.0, 0.1]) + t * np.array([0.2, 0.2, 0.5, 0.1])
fund = pd.Series(
    (styles.to_numpy() * mix).sum(1) + 0.0015 + rng.normal(0, 0.006, 120),
    index=idx,
    name="Example Equity Fund",
)

res = style_analysis(fund, styles, bootstrap=500)
print(res.summary())

roll = rolling_style(fund, styles, window=36)
print("out-of-sample selection:", roll.oos_summary())

style_weights_plot(res)
rolling_style_plot(roll)
style_fit_plot(res)
plt.show()
