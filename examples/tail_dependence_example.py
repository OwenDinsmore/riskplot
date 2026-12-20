"""Tail dependence: do two assets crash together more than correlation implies?

Simulates two pairs of returns with the *same* correlation (0.5): one from a
Gaussian copula and one from a Student-t copula (3 degrees of freedom). Their
correlation matrices look alike, but only the t pair has joint crashes that
persist in the far tail. The plots make that difference visible.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp

rng = np.random.default_rng(42)
n = 2500
cov = [[1.0, 0.5], [0.5, 1.0]]
gauss = rng.multivariate_normal([0, 0], cov, n) * 0.01
student = rng.multivariate_normal([0, 0], cov, n) * np.sqrt(3 / rng.chisquare(3, n))[:, None]
student *= 0.01 / student.std(axis=0)

returns = pd.DataFrame(
    {
        "gauss_a": gauss[:, 0],
        "gauss_b": gauss[:, 1],
        "t_a": student[:, 0],
        "t_b": student[:, 1],
    }
)
print(returns.corr().round(2))
print(
    rp.tail_dependence(returns["t_a"], returns["t_b"], [0.01, 0.05])[
        ["tail", "q", "lambda", "gaussian", "excess", "n_joint"]
    ].round(3)
)

fig, axes = plt.subplots(2, 2, figsize=(11, 10))
rp.copula_scatter(returns["gauss_a"], returns["gauss_b"], q=0.05, ax=axes[0, 0])
rp.copula_scatter(returns["t_a"], returns["t_b"], q=0.05, ax=axes[0, 1])
rp.tail_dependence_plot(returns["t_a"], returns["t_b"], tail="lower", ax=axes[1, 0])
rp.tail_dependence_heatmap(returns, q=0.05, excess=True, ax=axes[1, 1])
fig.tight_layout()
fig.savefig("tail_dependence_example.png", dpi=120)
print("saved tail_dependence_example.png")
