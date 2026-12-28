"""Expected credit loss (IFRS 9 / CECL).

Builds PD term structures from an annual rating-migration matrix, stages a
simulated loan book (PD increase since origination, 30/90 dpd backstops),
measures 12-month and lifetime ECL under three weighted macro scenarios,
compares IFRS 9 with CECL, shows the stage-2 cliff and reconciles the
allowance between two reporting dates.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskplot.charts import ecl  # noqa: E402

grades = ["AA", "A", "BBB", "BB", "B", "D"]
matrix = pd.DataFrame(
    [
        [0.91, 0.08, 0.007, 0.002, 0.0005, 0.0005],
        [0.02, 0.91, 0.06, 0.007, 0.002, 0.001],
        [0.002, 0.05, 0.89, 0.045, 0.01, 0.003],
        [0.0005, 0.005, 0.07, 0.84, 0.07, 0.0145],
        [0.0, 0.002, 0.005, 0.08, 0.86, 0.053],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ],
    index=grades,
    columns=grades,
)
curves = ecl.cumulative_pd_from_matrix(matrix, 30)
print(curves[[1, 5, 10]].round(4))

rng = np.random.default_rng(7)
n = 400
orig = rng.choice(grades[:-1], n, p=[0.1, 0.3, 0.35, 0.18, 0.07])
P = matrix.drop(index="D")
current = [rng.choice(grades, p=P.loc[g].to_numpy()) for g in orig]
current = [g if g != "D" else "B" for g in current]
book = pd.DataFrame(
    {
        "loan_id": np.arange(n),
        "origination_grade": orig,
        "grade": current,
        "balance": rng.lognormal(11, 0.6, n).round(0),
        "term": rng.uniform(1, 10, n).round(1),
        "rate": rng.uniform(0.04, 0.09, n),
        "lgd": rng.uniform(0.25, 0.55, n),
        "days_past_due": rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 35, 95], n),
    }
)

scenarios = {
    "upside": {"weight": 0.25, "z": [1.0, 0.5]},
    "base": {"weight": 0.50, "z": None},  # through-the-cycle curves
    "downside": {"weight": 0.25, "z": [-2.0, -1.0], "lgd_multiplier": 1.15},
}
res = ecl.portfolio_ecl(book, curves, scenarios=scenarios, rho=0.15)
print(res.to_markdown())
cecl = ecl.portfolio_ecl(book, curves, standard="cecl", scenarios=scenarios)
print(f"\nCECL allowance {cecl.total_ecl:,.0f} vs IFRS 9 {res.total_ecl:,.0f}")
print(ecl.cliff_effect(res).round(2))

# Next quarter: 20 loans repaid, 30 new, a few downgrades.
nxt = book.iloc[20:].copy()
nxt["term"] = (nxt["term"] - 0.25).clip(lower=0.25)
down = nxt.sample(25, random_state=1).index
nxt.loc[down, "grade"] = "B"
new = book.sample(30, random_state=2).assign(loan_id=np.arange(n, n + 30))
new["origination_grade"] = new["grade"]
new["days_past_due"] = 0
nxt = pd.concat([nxt, new], ignore_index=True)
res2 = ecl.portfolio_ecl(nxt, curves, scenarios=scenarios, rho=0.15)
mv = ecl.ecl_movement(res, res2)
print(mv.round(0))

fig, axes = ecl.ecl_dashboard(res2, curves=curves, movement=mv)
fig.savefig("ecl_dashboard.png", dpi=120)
print("saved ecl_dashboard.png")
