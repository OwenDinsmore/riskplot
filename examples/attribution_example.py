"""Brinson attribution example: one quarter and a Carino-linked year."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp

sectors = ["Tech", "Financials", "Energy", "Health", "Utilities"]
wp = {
    "Tech": 0.35,
    "Financials": 0.20,
    "Energy": 0.05,
    "Health": 0.25,
    "Utilities": 0.15,
}
wb = {
    "Tech": 0.28,
    "Financials": 0.22,
    "Energy": 0.10,
    "Health": 0.25,
    "Utilities": 0.15,
}
rb = {
    "Tech": 0.060,
    "Financials": 0.020,
    "Energy": -0.040,
    "Health": 0.015,
    "Utilities": 0.010,
}
rp_ = {
    "Tech": 0.072,
    "Financials": 0.018,
    "Energy": -0.030,
    "Health": 0.025,
    "Utilities": 0.008,
}

quarter = rp.brinson_attribution(wp, wb, rp_, rb)
print(quarter.table.round(5))
print(quarter.summary().round(5))

rng = np.random.default_rng(7)
rows = []
for q in range(1, 5):
    w_b = rng.dirichlet(np.ones(len(sectors)) * 5)
    w_p = rng.dirichlet(w_b * 50)
    r_b = rng.normal(0.015, 0.04, len(sectors))
    r_p = r_b + rng.normal(0.002, 0.01, len(sectors))
    rows += [
        {
            "period": f"Q{q}",
            "segment": s,
            "wp": w_p[i],
            "wb": w_b[i],
            "rp": r_p[i],
            "rb": r_b[i],
        }
        for i, s in enumerate(sectors)
    ]
year = rp.linked_attribution(pd.DataFrame(rows))
print(year.by_period.round(5))
print(year.summary().round(5))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
rp.attribution_plot(quarter, ax=axes[0])
rp.attribution_waterfall(year, ax=axes[1], title="Linked year: benchmark to portfolio")
fig.tight_layout()
fig.savefig("attribution_example.png", dpi=120)
