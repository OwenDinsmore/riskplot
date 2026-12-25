"""Option book Greeks, scenario ladder and P&L explain.

Run: python examples/greeks_example.py  (writes greeks_dashboard.png)
"""

import pandas as pd

from riskplot.charts import greeks as gk

book = pd.DataFrame(
    [
        # short at-the-money calls, long downside puts, delta hedge in stock
        dict(
            underlying="SPX",
            type="call",
            strike=100,
            expiry=0.5,
            quantity=-10,
            multiplier=100,
            spot=100,
            vol=0.20,
            rate=0.03,
        ),
        dict(
            underlying="SPX",
            type="put",
            strike=90,
            expiry=0.25,
            quantity=15,
            multiplier=100,
            spot=100,
            vol=0.25,
            rate=0.03,
        ),
        dict(underlying="SPX", type="stock", quantity=300, spot=100),
        # a high-beta single name
        dict(
            underlying="XYZ",
            type="call",
            strike=55,
            expiry=1.0,
            quantity=20,
            multiplier=100,
            spot=50,
            vol=0.35,
            rate=0.03,
            div=0.01,
            beta=1.5,
        ),
    ]
)

print(
    gk.book_greeks(book)[
        ["value", "beta_delta_1pct", "gamma_1pct", "vega_1pt", "theta_1d"]
    ].round(1)
)

ladder = gk.scenario_ladder(book)
print("\nFull-revaluation ladder (rows: vol shift, cols: market shock)")
print(ladder.full.round(0))
print("\nSummary:", {k: round(v, 3) for k, v in ladder.summary().items()})

ex = gk.pnl_explain(
    book, {"SPX": 96.0, "XYZ": 47.0}, vol_shift={"SPX": 0.04}, dt=1 / 365
)
print("\nP&L explain for a -4% SPX day with +4 vol points")
print(ex.to_frame().round(1))

fig = gk.greeks_dashboard(book, ladder)
fig.savefig("greeks_dashboard.png", dpi=120)
