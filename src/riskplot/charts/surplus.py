"""Surplus (asset-liability) risk for pension funds, insurers and endowments.

When a portfolio exists to pay a stream of liabilities, the risk that matters
is the volatility of the *surplus* ``S = A - L`` (or of the funding ratio
``F = A / L``), not the volatility of assets.  Long bonds look risky on an
asset-only view but hedge a long-duration liability; cash looks safe but
leaves the plan fully exposed to falling rates.  This module measures that
risk, decomposes it and finds the portfolios that minimise it.

Conventions: returns are per period (usually annual) and ``funding_ratio``
is ``F = A / L`` at the start of the period.  The surplus return per unit of
assets is (Sharpe and Tint, 1990)

    ``R_S = R_A - R_L / F``

so with asset weights ``w``, asset covariance ``Sigma``, asset-liability
covariances ``c = Cov(R, R_L)`` and liability variance ``s2``

    ``Var(R_S) = w' Sigma w - (2 / F) w' c + s2 / F^2``.

Liabilities
    :func:`liability_pv` - present value, Macaulay / modified duration and
    convexity of a cash-flow schedule on a flat rate or a zero curve.
    :func:`liability_returns` - period total returns of the liability
    (repricing at each period's discount rate plus benefits paid), so a rate
    history becomes the liability "asset" that the plan is short.
    :func:`rate_hedge_ratio` - share of the liability's dollar duration
    covered by the assets' dollar duration.

Risk
    :func:`surplus_risk` - surplus volatility, the asset-only volatility, the
    tracking error to liabilities, and an exact Euler decomposition into each
    asset's contribution plus the (unhedged) liability term.
    :func:`liability_hedging_portfolio` - fully invested portfolio with the
    minimum surplus variance (closed form, or long-only).
    :func:`surplus_frontier` - Sharpe-Tint surplus efficient frontier: minimum
    surplus volatility for each target surplus return, next to the asset-only
    frontier evaluated in surplus space.
    :func:`funding_ratio_shortfall` - probability that the funding ratio is
    below a threshold at a horizon when assets and liabilities follow
    correlated geometric Brownian motions (closed form, lognormal ``F``).
    :func:`simulate_funding_ratio` - Monte Carlo funding-ratio paths with
    optional contributions, the first-passage probability and surplus at
    risk.
    :func:`surplus_history` - realised funding-ratio path and surplus returns
    from asset and liability return histories with a rebalanced portfolio.

Plots
    :func:`contribution_plot`, :func:`frontier_plot`,
    :func:`funding_fan_plot`, :func:`surplus_dashboard`.

References: Sharpe and Tint (1990), "Liabilities - a new approach";
Leibowitz, Kogelman and Bader (1992) on surplus optimisation; Waring (2004)
on liability-relative risk budgets.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "liability_pv",
    "liability_returns",
    "rate_hedge_ratio",
    "surplus_risk",
    "liability_hedging_portfolio",
    "surplus_frontier",
    "funding_ratio_shortfall",
    "simulate_funding_ratio",
    "surplus_history",
    "contribution_plot",
    "frontier_plot",
    "funding_fan_plot",
    "surplus_dashboard",
]


# --------------------------------------------------------------- liabilities
def _flows(cashflows, times):
    cf = np.asarray(cashflows, dtype=float).ravel()
    t = np.asarray(times, dtype=float).ravel()
    if cf.shape != t.shape or cf.size == 0:
        raise ValueError("cashflows and times must be non-empty and equal length")
    if np.any(t < 0) or not np.all(np.isfinite(cf)) or not np.all(np.isfinite(t)):
        raise ValueError("times must be non-negative and all values finite")
    return cf, t


def _zero_rates(rate, t):
    if callable(rate):
        z = np.asarray(rate(t), dtype=float)
    else:
        z = np.broadcast_to(np.asarray(rate, dtype=float), t.shape).astype(float)
    if np.any(z <= -1):
        raise ValueError("rates must exceed -100%")
    return z


def liability_pv(cashflows, times, rate) -> dict:
    """PV and rate sensitivities of a liability cash-flow schedule.

    ``rate`` is a flat annually compounded rate, an array of zero rates (one
    per cash flow) or a callable ``rate(times)``.  Durations and convexity
    are for a parallel shift of the annually compounded zero curve:
    ``modified = sum t cf v / (1 + z) / PV``, ``convexity = sum t (t+1) cf v
    / (1 + z)^2 / PV`` with ``v = (1 + z)^-t``.  ``dv01`` is the PV change for
    a one basis point fall in rates (positive for positive cash flows).
    """
    cf, t = _flows(cashflows, times)
    z = _zero_rates(rate, t)
    v = (1.0 + z) ** -t
    pv_i = cf * v
    pv = float(pv_i.sum())
    if pv == 0:
        raise ValueError("liability present value is zero")
    mac = float((t * pv_i).sum() / pv)
    mod = float((t * pv_i / (1.0 + z)).sum() / pv)
    conv = float((t * (t + 1.0) * pv_i / (1.0 + z) ** 2).sum() / pv)
    return {
        "pv": pv,
        "macaulay_duration": mac,
        "modified_duration": mod,
        "convexity": conv,
        "dv01": pv * mod * 1e-4,
    }


def liability_returns(cashflows, times, rates, dt: float = 1.0) -> pd.Series:
    """Total return of a liability schedule along a history of flat rates.

    ``rates`` is a series of flat annually compounded discount rates observed
    at the start of each period (length ``n + 1`` gives ``n`` returns).  In
    period ``k`` the schedule ages by ``dt``; flows falling due within the
    period are paid (counted at face value in the return) and the remainder
    is repriced at the new rate:

        ``R_k = (paid_k + PV(r_{k+1}, remaining)) / PV(r_k, schedule_k) - 1``.

    With a constant rate ``r`` and ``dt = 1`` every return equals ``r``.
    """
    cf, t = _flows(cashflows, times)
    r = pd.Series(rates, dtype=float)
    if len(r) < 2 or r.isna().any():
        raise ValueError("rates needs at least two non-missing observations")
    out = []
    for k in range(len(r) - 1):
        tk = t - k * dt
        alive = tk > 0
        if not alive.any():
            break
        start = float((cf[alive] * (1 + r.iloc[k]) ** -tk[alive]).sum())
        t1 = tk[alive] - dt
        paid = cf[alive][t1 <= 0]
        # flows paid during the period are reinvested to period end at r_k
        paid_val = float(
            (paid * (1 + r.iloc[k]) ** (-t1[t1 <= 0])).sum() if paid.size else 0.0
        )
        rem = t1 > 0
        end = float((cf[alive][rem] * (1 + r.iloc[k + 1]) ** -t1[rem]).sum())
        out.append((paid_val + end) / start - 1.0)
    return pd.Series(out, index=r.index[1 : len(out) + 1], name="liability_return")


def rate_hedge_ratio(asset_value, asset_duration, liability_value, liability_duration):
    """Interest-rate hedge ratio: asset dollar duration / liability dollar duration."""
    denom = float(liability_value) * float(liability_duration)
    if denom == 0:
        raise ValueError("liability dollar duration is zero")
    return float(asset_value) * float(asset_duration) / denom


# ---------------------------------------------------------------------- risk
def _inputs(cov, liab_cov, liab_var, names=None):
    S = np.atleast_2d(np.asarray(cov, dtype=float))
    c = np.asarray(liab_cov, dtype=float).ravel()
    n = S.shape[0]
    if S.shape != (n, n) or c.shape != (n,):
        raise ValueError("cov must be n x n and liab_cov length n")
    if not np.allclose(S, S.T):
        raise ValueError("cov must be symmetric")
    s2 = float(liab_var)
    if s2 < 0:
        raise ValueError("liab_var must be non-negative")
    if names is None:
        names = getattr(cov, "columns", None)
    names = list(names) if names is not None else [f"asset{i}" for i in range(n)]
    return S, c, s2, names


def _check_f(funding_ratio):
    f = float(funding_ratio)
    if not np.isfinite(f) or f <= 0:
        raise ValueError("funding_ratio must be positive")
    return f


def surplus_risk(weights, cov, liab_cov, liab_var, funding_ratio, names=None) -> dict:
    """Surplus volatility and its exact Euler decomposition.

    Returns ``surplus_vol`` (std of ``R_S = R_A - R_L / F``), ``asset_vol``,
    ``liability_vol``, ``tracking_error`` (std of ``R_A - R_L``, the ``F = 1``
    case), ``liability_beta`` (``w' c / s2``, the share of liability risk the
    assets hedge) and a ``contributions`` series whose entries sum to
    ``surplus_vol``: asset ``i`` contributes ``w_i (Sigma w - c / F)_i /
    sigma_S`` and the liability term is ``(s2 / F^2 - w' c / F) / sigma_S``.
    """
    S, c, s2, names = _inputs(cov, liab_cov, liab_var, names)
    w = np.asarray(weights, dtype=float).ravel()
    if w.shape != c.shape:
        raise ValueError("weights must have one entry per asset")
    f = _check_f(funding_ratio)
    Sw = S @ w
    var_a = float(w @ Sw)
    wc = float(w @ c)
    var_s = var_a - 2.0 * wc / f + s2 / f**2
    var_s = max(var_s, 0.0)
    vol = np.sqrt(var_s)
    if vol > 0:
        contrib = w * (Sw - c / f) / vol
        liab = (s2 / f**2 - wc / f) / vol
    else:
        contrib = np.zeros_like(w)
        liab = 0.0
    contributions = pd.Series(
        np.append(contrib, liab), index=names + ["liabilities"], name="contribution"
    )
    return {
        "surplus_vol": float(vol),
        "asset_vol": float(np.sqrt(max(var_a, 0.0))),
        "liability_vol": float(np.sqrt(s2)),
        "tracking_error": float(np.sqrt(max(var_a - 2 * wc + s2, 0.0))),
        "liability_beta": wc / s2 if s2 > 0 else np.nan,
        "funding_ratio": f,
        "contributions": contributions,
    }


def _min_var_eq(S, b, A, d):
    """argmin w' S w - 2 w' b subject to A w = d (closed form)."""
    Si_b = np.linalg.solve(S, b)
    Si_At = np.linalg.solve(S, A.T)
    lam = np.linalg.solve(A @ Si_At, d - A @ Si_b)
    return Si_b + Si_At @ lam


def _min_var_long(S, b, A, d, w0):
    n = len(b)
    res = optimize.minimize(
        lambda w: w @ S @ w - 2 * w @ b,
        w0,
        jac=lambda w: 2 * (S @ w - b),
        bounds=[(0.0, None)] * n,
        constraints=[{"type": "eq", "fun": lambda w: A @ w - d, "jac": lambda w: A}],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"long-only optimisation failed: {res.message}")
    return np.clip(res.x, 0.0, None)


def liability_hedging_portfolio(
    cov, liab_cov, liab_var, funding_ratio, long_only: bool = False, names=None
) -> dict:
    """Fully invested portfolio that minimises surplus variance.

    Unconstrained: ``w = Sigma^-1 (c / F + lambda 1)`` with ``lambda`` set so
    the weights sum to one.  ``long_only=True`` solves the same problem with
    ``w >= 0``.  Returns the weights and the :func:`surplus_risk` result.
    """
    S, c, s2, names = _inputs(cov, liab_cov, liab_var, names)
    f = _check_f(funding_ratio)
    A = np.ones((1, len(c)))
    d = np.array([1.0])
    w = _min_var_eq(S, c / f, A, d)
    if long_only and np.any(w < -1e-12):
        w = _min_var_long(S, c / f, A, d, np.full(len(c), 1.0 / len(c)))
    w = pd.Series(w, index=names, name="weight")
    return {"weights": w, "risk": surplus_risk(w.values, S, c, s2, f, names)}


def surplus_frontier(
    mean,
    cov,
    liab_mean,
    liab_cov,
    liab_var,
    funding_ratio,
    n_points: int = 25,
    long_only: bool = False,
    names=None,
) -> dict:
    """Sharpe-Tint surplus efficient frontier and the asset-only frontier.

    For each target asset return ``m`` between the minimum-surplus-variance
    portfolio's return and the highest attainable return, the surplus
    frontier minimises ``Var(R_S)`` subject to ``w' mu = m`` and full
    investment; its surplus return is ``m - mu_L / F``.  The asset-only
    frontier (minimise ``w' Sigma w`` at the same targets) is evaluated in
    surplus space for comparison: at every target it has surplus volatility
    at least as high.

    Returns ``surplus`` and ``asset_only`` frames (columns ``target``,
    ``surplus_return``, ``surplus_vol``, ``asset_vol`` and one weight column
    per asset) and ``hedge`` (the minimum-surplus-variance portfolio).
    """
    S, c, s2, names = _inputs(cov, liab_cov, liab_var, names)
    mu = np.asarray(mean, dtype=float).ravel()
    if mu.shape != c.shape:
        raise ValueError("mean must have one entry per asset")
    f = _check_f(funding_ratio)
    hedge = liability_hedging_portfolio(S, c, s2, f, long_only, names)
    lo = float(hedge["weights"].values @ mu)
    if long_only:
        hi = float(mu.max())
    else:
        # unconstrained: span to the return of the max asset (frontier is
        # unbounded above; this keeps it on a comparable scale)
        hi = float(max(mu.max(), lo))
    if hi <= lo:
        hi = lo + 1e-12
    targets = np.linspace(lo, hi, n_points)
    A = np.vstack([mu, np.ones_like(mu)])
    rows = {"surplus": [], "asset_only": []}
    for m in targets:
        d = np.array([m, 1.0])
        for kind, b in (("surplus", c / f), ("asset_only", np.zeros_like(c))):
            w = _min_var_eq(S, b, A, d)
            if long_only and np.any(w < -1e-10):
                w0 = np.full(len(c), 1.0 / len(c))
                try:
                    w = _min_var_long(S, b, A, d, w0)
                except RuntimeError:
                    continue
            r = surplus_risk(w, S, c, s2, f, names)
            row = {
                "target": m,
                "surplus_return": float(w @ mu) - float(liab_mean) / f,
                "surplus_vol": r["surplus_vol"],
                "asset_vol": r["asset_vol"],
            }
            row.update(dict(zip(names, w)))
            rows[kind].append(row)
    return {
        "surplus": pd.DataFrame(rows["surplus"]),
        "asset_only": pd.DataFrame(rows["asset_only"]),
        "hedge": hedge,
        "funding_ratio": f,
    }


def funding_ratio_shortfall(
    funding_ratio,
    threshold,
    horizon,
    mu_a: float,
    sigma_a: float,
    mu_l: float,
    sigma_l: float,
    rho: float,
):
    """P(F_T < threshold) when A and L are correlated GBMs.

    ``ln F_T ~ N(ln F_0 + (mu_a - sigma_a^2/2 - mu_l + sigma_l^2/2) T,
    (sigma_a^2 + sigma_l^2 - 2 rho sigma_a sigma_l) T)``.  ``threshold`` and
    ``horizon`` may be arrays (broadcast).  Also returns the funding ratio
    quantile ``F_T`` at the 5% level as ``f_5pct``.
    """
    f0 = _check_f(funding_ratio)
    if not -1 <= rho <= 1 or sigma_a < 0 or sigma_l < 0:
        raise ValueError("need -1 <= rho <= 1 and non-negative volatilities")
    T = np.asarray(horizon, dtype=float)
    k = np.asarray(threshold, dtype=float)
    if np.any(T <= 0) or np.any(k <= 0):
        raise ValueError("horizon and threshold must be positive")
    m = (mu_a - sigma_a**2 / 2 - mu_l + sigma_l**2 / 2) * T
    v = (sigma_a**2 + sigma_l**2 - 2 * rho * sigma_a * sigma_l) * T
    sd = np.sqrt(np.maximum(v, 0.0))
    sd = np.where(sd < 1e-12, 0.0, sd)  # rounding noise when A and L coincide
    x = np.log(k / f0) - m
    det = sd == 0
    p = np.where(det, x > 1e-12, stats.norm.cdf(x / np.where(det, 1.0, sd)))
    f5 = f0 * np.exp(m + stats.norm.ppf(0.05) * sd)
    p = p.astype(float)
    return {
        "probability": float(p) if p.ndim == 0 else p,
        "f_5pct": float(f5) if np.ndim(f5) == 0 else f5,
        "log_mean": m,
        "log_sd": sd,
    }


def simulate_funding_ratio(
    funding_ratio,
    horizon: int,
    mu_a: float,
    sigma_a: float,
    mu_l: float,
    sigma_l: float,
    rho: float,
    contribution: float = 0.0,
    threshold: float = 1.0,
    n_paths: int = 10000,
    steps_per_year: int = 12,
    seed=0,
) -> dict:
    """Monte Carlo funding-ratio paths for correlated GBM assets and liabilities.

    ``contribution`` is paid into assets each year as a share of the current
    liability (spread evenly over the steps; negative for net outflows).
    Liabilities start at 1.  Returns ``paths`` (``n_paths x (n_steps + 1)``
    funding ratios), ``times``, the terminal ``shortfall`` probability
    ``P(F_T < threshold)``, the first-passage probability of touching the
    threshold at any later grid date, ``surplus_at_risk`` (5% quantile of the terminal
    surplus ``A_T - L_T`` in units of initial liabilities, reported as a loss
    relative to the initial surplus) and Wilson CIs for both probabilities.
    """
    f0 = _check_f(funding_ratio)
    if horizon <= 0 or n_paths < 1 or steps_per_year < 1:
        raise ValueError("horizon, n_paths and steps_per_year must be positive")
    rng = np.random.default_rng(seed)
    n = int(round(horizon * steps_per_year))
    dt = horizon / n
    z1 = rng.standard_normal((n_paths, n))
    z2 = rho * z1 + np.sqrt(max(1 - rho**2, 0.0)) * rng.standard_normal((n_paths, n))
    ga = np.exp((mu_a - sigma_a**2 / 2) * dt + sigma_a * np.sqrt(dt) * z1)
    gl = np.exp((mu_l - sigma_l**2 / 2) * dt + sigma_l * np.sqrt(dt) * z2)
    A = np.empty((n_paths, n + 1))
    L = np.empty((n_paths, n + 1))
    A[:, 0], L[:, 0] = f0, 1.0
    for j in range(n):
        L[:, j + 1] = L[:, j] * gl[:, j]
        A[:, j + 1] = A[:, j] * ga[:, j] + contribution * dt * L[:, j]
        A[:, j + 1] = np.maximum(A[:, j + 1], 0.0)
    F = A / L
    term = F[:, -1] < threshold
    touched = (F[:, 1:] < threshold).any(axis=1)
    surplus = A[:, -1] - L[:, -1]
    sar = (f0 - 1.0) - float(np.quantile(surplus, 0.05))

    def wilson(k):
        z = 1.96
        p = k / n_paths
        den = 1 + z**2 / n_paths
        mid = (p + z**2 / (2 * n_paths)) / den
        half = z * np.sqrt(p * (1 - p) / n_paths + z**2 / (4 * n_paths**2)) / den
        return (float(mid - half), float(mid + half))

    return {
        "paths": F,
        "times": np.linspace(0, horizon, n + 1),
        "shortfall": float(term.mean()),
        "shortfall_ci": wilson(term.sum()),
        "first_passage": float(touched.mean()),
        "first_passage_ci": wilson(touched.sum()),
        "surplus_at_risk": sar,
        "threshold": threshold,
    }


def surplus_history(
    asset_returns, weights, liability_returns, funding_ratio: float = 1.0
) -> pd.DataFrame:
    """Realised funding ratio and surplus returns for a rebalanced portfolio.

    ``asset_returns`` is a ``T x n`` frame, ``liability_returns`` a length-T
    series on the same index.  Each period the portfolio is rebalanced to
    ``weights``; ``F_{t+1} = F_t (1 + R_A) / (1 + R_L)`` and the surplus
    return uses the funding ratio known at the start of the period.
    """
    R = pd.DataFrame(asset_returns).astype(float)
    rl = pd.Series(liability_returns, dtype=float)
    if len(rl) != len(R):
        raise ValueError("asset and liability returns must have equal length")
    rl.index = R.index
    w = np.asarray(weights, dtype=float).ravel()
    if w.shape != (R.shape[1],):
        raise ValueError("weights must have one entry per asset column")
    ra = R.values @ w
    f = _check_f(funding_ratio)
    fr, rs = [], []
    for a, lr in zip(ra, rl.values):
        rs.append(a - lr / f)
        f = f * (1 + a) / (1 + lr)
        fr.append(f)
    return pd.DataFrame(
        {
            "asset_return": ra,
            "liability_return": rl.values,
            "surplus_return": rs,
            "funding_ratio": fr,
        },
        index=R.index,
    )


# --------------------------------------------------------------------- plots
def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    return ax


def _pct(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"{v:.1%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def contribution_plot(risk: dict, ax=None):
    """Bars of each asset's and the liabilities' surplus-vol contribution."""
    ax = _ax(ax)
    c = risk["contributions"]
    colors = [
        "C3" if i == "liabilities" else ("C0" if v >= 0 else "C2") for i, v in c.items()
    ]
    ax.barh(c.index, c.values, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    _pct(ax, "x")
    ax.set_xlabel("contribution to surplus volatility")
    ax.set_title(
        f"Surplus vol {risk['surplus_vol']:.2%} vs asset vol {risk['asset_vol']:.2%}"
        f" (F = {risk['funding_ratio']:.2f})"
    )
    ax.invert_yaxis()
    return ax


def frontier_plot(frontier: dict, ax=None):
    """Surplus frontier vs asset-only frontier in surplus risk/return space."""
    ax = _ax(ax)
    s, a = frontier["surplus"], frontier["asset_only"]
    ax.plot(
        s["surplus_vol"], s["surplus_return"], color="C0", label="surplus-efficient"
    )
    ax.plot(
        a["surplus_vol"],
        a["surplus_return"],
        color="C1",
        ls="--",
        label="asset-only efficient",
    )
    h = frontier["hedge"]["risk"]
    if len(s):
        ax.scatter(
            [h["surplus_vol"]],
            [s["surplus_return"].iloc[0]],
            color="C3",
            zorder=3,
            label="liability hedge",
        )
    _pct(ax, "x")
    _pct(ax, "y")
    ax.set_xlabel("surplus volatility")
    ax.set_ylabel("expected surplus return")
    ax.set_title(f"Surplus efficient frontier (F = {frontier['funding_ratio']:.2f})")
    ax.legend()
    return ax


def funding_fan_plot(sim: dict, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95), ax=None):
    """Funding-ratio quantile fan with the threshold and shortfall odds."""
    ax = _ax(ax)
    t = sim["times"]
    q = np.quantile(sim["paths"], quantiles, axis=0)
    k = len(quantiles)
    for i in range(k // 2):
        ax.fill_between(
            t,
            q[i],
            q[k - 1 - i],
            color="C0",
            alpha=0.15 + 0.15 * i,
            label=f"{quantiles[i]:.0%}-{quantiles[k - 1 - i]:.0%}",
        )
    ax.plot(t, q[k // 2], color="C0", label="median")
    ax.axhline(sim["threshold"], color="C3", ls="--", lw=1, label="threshold")
    ax.set_xlabel("years")
    ax.set_ylabel("funding ratio")
    ax.set_title(
        f"P(F_T < {sim['threshold']:.2f}) = {sim['shortfall']:.1%},"
        f" ever below = {sim['first_passage']:.1%}"
    )
    ax.legend(loc="upper left", fontsize=8)
    return ax


def surplus_dashboard(
    mean,
    cov,
    liab_mean,
    liab_cov,
    liab_var,
    weights,
    funding_ratio,
    horizon=10,
    names=None,
    n_paths=4000,
    seed=0,
    threshold=None,
):
    """Contributions, frontier, hedge vs current portfolio and funding fan.

    ``threshold`` for the funding fan defaults to full funding (1.0) for a
    funded plan and to 90% of the current funding ratio for an underfunded
    one (a further 10% deterioration).
    """
    if threshold is None:
        threshold = 1.0 if funding_ratio >= 1 else 0.9 * funding_ratio
    S, c, s2, names = _inputs(cov, liab_cov, liab_var, names)
    mu = np.asarray(mean, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    risk = surplus_risk(w, S, c, s2, funding_ratio, names)
    fr = surplus_frontier(
        mu, S, liab_mean, c, s2, funding_ratio, long_only=True, names=names
    )
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2)
    contribution_plot(risk, ax=fig.add_subplot(gs[0, 0]))
    ax = frontier_plot(fr, ax=fig.add_subplot(gs[0, 1]))
    ax.scatter(
        [risk["surplus_vol"]],
        [w @ mu - liab_mean / funding_ratio],
        marker="x",
        color="k",
        zorder=4,
        label="current",
    )
    ax.legend()
    ax3 = fig.add_subplot(gs[1, 0])
    hw = fr["hedge"]["weights"]
    x = np.arange(len(names))
    ax3.bar(x - 0.2, w, 0.4, label="current")
    ax3.bar(x + 0.2, hw.values, 0.4, label="liability hedge")
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=30)
    _pct(ax3)
    ax3.set_title("Weights: current vs minimum surplus risk")
    ax3.legend()
    sd_a = np.sqrt(w @ S @ w)
    rho = float(w @ c) / (sd_a * np.sqrt(s2)) if sd_a > 0 and s2 > 0 else 0.0
    sim = simulate_funding_ratio(
        funding_ratio,
        horizon,
        float(w @ mu),
        float(sd_a),
        float(liab_mean),
        float(np.sqrt(s2)),
        float(np.clip(rho, -1, 1)),
        n_paths=n_paths,
        seed=seed,
        steps_per_year=4,
        threshold=threshold,
    )
    funding_fan_plot(sim, ax=fig.add_subplot(gs[1, 1]))
    fig.tight_layout()
    return fig
