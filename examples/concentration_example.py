"""Concentration-risk example: a loan book that looks diversified by count."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp

rng = np.random.default_rng(7)
names = [f"obligor_{i:03d}" for i in range(200)]
book = pd.Series(
    rng.lognormal(mean=0, sigma=1.6, size=200), index=names, name="loan book"
)
sector = pd.Series(
    rng.choice(["energy", "banks", "retail", "tech", "utilities"], 200), index=names
)
equal = pd.Series(np.full(200, book.mean()), index=names, name="equal-weight")

print(rp.concentration_metrics(book))
print(rp.concentration_by_group(book, sector))

dates = pd.date_range("2025-01-31", periods=12, freq="ME")
top5 = book.index.isin(book.nlargest(5).index)
drift = np.linspace(0, 1.5, 12)[:, None] * top5  # the five largest names keep growing
panel = pd.DataFrame(book.to_numpy() * np.exp(drift), index=dates, columns=names)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
rp.pareto_chart(book, top=20, ax=axes[0])
rp.lorenz_plot(equal, ax=axes[1])
rp.lorenz_plot(book, ax=axes[1])
rp.concentration_history_plot(panel, ax=axes[2])
fig.tight_layout()
fig.savefig("concentration_example.png", dpi=120)
print("saved concentration_example.png")
