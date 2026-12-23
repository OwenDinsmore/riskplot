#!/usr/bin/env python3
"""Black-Litterman example: equilibrium returns blended with two views.

Run from the repository root::

    python examples/blacklitterman_example.py

Writes ``blacklitterman_dashboard.png`` to the current directory.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts.blacklitterman import (  # noqa: E402
    black_litterman,
    black_litterman_dashboard,
)


def main() -> None:
    names = ["US", "Europe", "Japan", "EM", "UK", "Pacific ex-JP"]
    vols = np.array([0.16, 0.18, 0.17, 0.23, 0.17, 0.20])
    corr = np.full((6, 6), 0.6) + np.eye(6) * 0.4
    corr[0, 1] = corr[1, 0] = 0.75
    corr[1, 4] = corr[4, 1] = 0.85
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=names, columns=names)
    market_caps = pd.Series([46.0, 12.0, 5.5, 10.0, 3.5, 2.5], index=names)

    views = [
        # absolute: Japan earns 7% excess, fairly confident
        {"assets": "Japan", "return": 0.07, "confidence": 0.6},
        # relative: EM beats US by 2%, low confidence
        {"assets": {"EM": 1, "US": -1}, "return": 0.02, "confidence": 0.3},
    ]
    res = black_litterman(cov, market_caps, views, sharpe=0.4, tau=0.05)

    pd.set_option("display.width", 120)
    print(f"risk aversion delta = {res.delta:.2f} (market Sharpe 0.4)")
    print(res.summary().round(4))
    print()
    print(res.views.round(4))

    fig, _ = black_litterman_dashboard(res)
    fig.savefig("blacklitterman_dashboard.png", dpi=120)
    print("saved blacklitterman_dashboard.png")


if __name__ == "__main__":
    main()
