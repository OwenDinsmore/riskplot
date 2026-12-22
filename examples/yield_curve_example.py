"""Yield-curve fitting example: Nelson-Siegel / Svensson fits, factors, key rates.

Builds a synthetic monthly zero-curve panel whose slope inverts over time,
fits Nelson-Siegel and Svensson curves to the latest date, tracks
level/slope/curvature through time and computes key-rate durations of a
10-year bond.  Run from the repository root:

    python examples/yield_curve_example.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts.yieldcurve import (  # noqa: E402
    DIEBOLD_LI_TAU,
    bond_cashflows,
    curve_factors,
    curve_history_plot,
    curve_residual_plot,
    factor_history_plot,
    fit_yield_curve,
    key_rate_duration_plot,
    key_rate_durations,
    parse_tenor,
    svensson_yield,
    yield_curve_plot,
)


def synthetic_panel(n_months=60, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-31", periods=n_months, freq="ME")
    tenors = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
    t = np.array([parse_tenor(x) for x in tenors])
    level = 0.025 + np.cumsum(rng.normal(0.0003, 0.0012, n_months))
    slope = np.linspace(0.025, -0.012, n_months) + rng.normal(0, 0.002, n_months)
    curvature = 0.004 + rng.normal(0, 0.003, n_months)
    rows = []
    for b0, s, c in zip(level, slope, curvature):
        y = svensson_yield(t, b0, -s, c, -0.006, DIEBOLD_LI_TAU, 9.0)
        rows.append(y + rng.normal(0, 0.0003, t.size))  # ~3bp quote noise
    return pd.DataFrame(rows, index=dates, columns=tenors)


def main(out_dir="."):
    panel = synthetic_panel()
    latest = panel.iloc[-1]

    ns = fit_yield_curve(yields=latest, model="nelson-siegel")
    sv = fit_yield_curve(yields=latest, model="svensson")
    for fit in (ns, sv):
        s = fit.summary()
        print(f"{s['model']:>14}: rmse {s['rmse_bp']:.2f}bp, shape {s['shape']}")

    factors = curve_factors(panel)  # Diebold-Li fixed tau
    print(factors[["level", "slope", "curvature", "shape"]].tail())

    krd = key_rate_durations(sv, bond_cashflows(10, 0.04))
    print(krd.round(4))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    yield_curve_plot(sv, ax=axes[0, 0])
    curve_residual_plot(sv, ax=axes[0, 1])
    key_rate_duration_plot(krd, ax=axes[1, 0])
    yield_curve_plot(ns, ax=axes[1, 1], show_forward=False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/yield_curve_fit.png", dpi=120)

    fig, _ = factor_history_plot(factors)
    fig.savefig(f"{out_dir}/yield_curve_factors.png", dpi=120)
    fig, _ = curve_history_plot(panel)
    fig.savefig(f"{out_dir}/yield_curve_history.png", dpi=120)
    plt.close("all")


if __name__ == "__main__":
    main()
