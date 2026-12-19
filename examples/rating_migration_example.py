"""Rating migration matrix example.

Simulates 16 years of annual ratings for 3,000 issuers from a known one-year
transition matrix, then estimates it back with the cohort and duration
estimators, draws the migration heatmap and the cumulative default curves.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot import cumulative_default_curve, migration_heatmap, transition_matrix

GRADES = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D"]
P = np.array(
    [
        [0.90, 0.08, 0.015, 0.004, 0.001, 0, 0, 0],
        [0.01, 0.90, 0.07, 0.015, 0.004, 0.001, 0, 0],
        [0.001, 0.02, 0.91, 0.06, 0.006, 0.002, 0.0005, 0.0005],
        [0, 0.002, 0.04, 0.89, 0.05, 0.01, 0.004, 0.004],
        [0, 0, 0.003, 0.06, 0.83, 0.08, 0.012, 0.015],
        [0, 0, 0.002, 0.004, 0.06, 0.83, 0.06, 0.044],
        [0, 0, 0, 0.002, 0.01, 0.11, 0.6, 0.278],
        [0, 0, 0, 0, 0, 0, 0, 1],
    ]
)
P = P / P.sum(axis=1, keepdims=True)


def simulate(n_issuers=3000, years=range(2000, 2016), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_issuers):
        s = int(rng.integers(0, 7))
        for y in years:
            rows.append((f"issuer{e}", pd.Timestamp(f"{y}-01-01"), GRADES[s]))
            if s == 7:
                break
            s = int(rng.choice(8, p=P[s]))
    return pd.DataFrame(rows, columns=["entity", "date", "rating"])


if __name__ == "__main__":
    ratings = simulate()
    tm = transition_matrix(ratings, scale=GRADES)  # cohort, 1-year
    print(tm.summary().round(3))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    migration_heatmap(tm, ax=ax1)
    cumulative_default_curve(tm, years=range(1, 11), ax=ax2)
    fig.tight_layout()
    fig.savefig("rating_migration_example.png", dpi=120)
    print("saved rating_migration_example.png")
