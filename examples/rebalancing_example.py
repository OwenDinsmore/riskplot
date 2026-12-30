"""Rebalancing policy risk for a 60/40 equity/bond mix on simulated returns."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from riskplot.charts import rebalancing as rb
from riskplot.charts.rebalancing import Policy


def simulate(n=252 * 15, seed=42):
    rng = np.random.default_rng(seed)
    cov = np.array([[0.16**2, -0.2 * 0.16 * 0.06], [-0.2 * 0.16 * 0.06, 0.06**2]])
    x = rng.multivariate_normal([0.07 / 252, 0.03 / 252], cov / 252, size=n)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(x, index=idx, columns=["equity", "bonds"])


def main():
    rets = simulate()
    target = pd.Series({"equity": 0.6, "bonds": 0.4})
    policies = [
        Policy("none"),
        Policy("periodic", every=1),
        Policy("calendar", freq="ME"),
        Policy("calendar", freq="QE"),
        Policy("calendar", freq="YE"),
        Policy("band", band=0.05),
        Policy("band", band=0.05, fraction=0.5),
        Policy("calendar", freq="QE", band=0.03),
    ]
    pd.set_option("display.width", 160)
    table = rb.compare_policies(rets, target, policies, cost_bps=10)
    cols = ["ann_growth", "tracking_error", "turnover_per_year", "max_drift"]
    print(table[cols].round(4))
    print(rb.band_frontier(rets, target, cost_bps=10)[cols[1:]].round(4))
    print(rb.diversification_return(rets, target))
    print(rb.policy_bootstrap(rets, target, policies[:4], n_boot=100).round(4))
    fig = rb.rebalancing_dashboard(rets, target, policies, cost_bps=10)
    fig.savefig("rebalancing_dashboard.png", dpi=110)


if __name__ == "__main__":
    main()
