#!/usr/bin/env python3
"""GARCH volatility example: fit, compare, forecast and diagnose.

Simulates eight years of daily returns with a leverage effect and fat tails,
then shows what riskplot.charts.garch tells you about them.
"""

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from riskplot.charts.garch import (
    compare_garch_models,
    garch_dashboard,
    plot_news_impact,
    plot_standardized_residuals,
    plot_volatility_term_structure,
    simulate_garch,
)


def main():
    # Daily returns (decimals): GJR-GARCH(1,1) with Student-t(6) shocks.
    r, _ = simulate_garch(
        2000, omega=0.02, alpha=0.02, beta=0.89, gamma=0.13, dist="t", nu=6, seed=7
    )
    returns = pd.Series(r / 100, index=pd.bdate_range("2018-01-01", periods=len(r)))

    comp = compare_garch_models(returns)
    print("Model comparison (sorted by BIC):")
    print(comp.table.round(3).to_string())

    best = comp.best
    print("\nBest model parameters (robust standard errors):")
    print(best.summary().round(4).to_string())
    print(
        f"\nPersistence {best.persistence:.3f}, half-life {best.half_life:.1f} days, "
        f"long-run vol {best.unconditional_volatility:.1%}"
    )

    print("\nResidual diagnostics:")
    print(best.diagnostics()[["statistic", "p_value", "pass"]].round(4).to_string())

    print("\nVolatility term structure (annualised):")
    print(best.term_structure().round(4).to_string())
    print("\nOne-day VaR / ES:")
    print(best.value_at_risk().round(5).to_string())

    peak = best.conditional_volatility.idxmax()
    fig, _ = garch_dashboard(best)
    fig.savefig("garch_dashboard.png", dpi=120)
    fig, _ = plot_volatility_term_structure(best, origins=[peak])
    fig.savefig("garch_term_structure.png", dpi=120)
    fig, _ = plot_news_impact(
        {"GARCH-t": comp.results[("garch", "t")], "GJR-t": comp.results[("gjr", "t")]}
    )
    fig.savefig("garch_news_impact.png", dpi=120)
    fig, _ = plot_standardized_residuals(best)
    fig.savefig("garch_residuals.png", dpi=120)
    print(
        "\nSaved garch_dashboard.png, garch_term_structure.png, "
        "garch_news_impact.png, garch_residuals.png"
    )


if __name__ == "__main__":
    main()
