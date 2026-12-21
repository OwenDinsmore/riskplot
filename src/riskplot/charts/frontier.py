"""Mean-variance efficient frontier.

Compute the Markowitz efficient frontier from expected returns and a covariance
matrix, locate the minimum-variance and maximum-Sharpe (tangency) portfolios,
measure how far an existing portfolio sits from the frontier, and plot the
frontier together with the capital market line and the weight transition map.

Two solvers are used:

* ``bounds=None`` (short sales allowed, no position limits): the exact
  closed-form solution (Merton, 1972).  Every frontier portfolio is a
  combination of ``inv(S) @ 1`` and ``inv(S) @ mu``.
* ``bounds=(lo, hi)`` (default ``(0, 1)``, long-only) or per-asset bounds: one
  quadratic programme per target return, solved with SciPy's SLSQP and
  warm-started from the neighbouring target.  The highest attainable return
  under the bounds is found exactly (it is a linear programme with a greedy
  solution), so the frontier always ends at a feasible portfolio.

All inputs are taken as already annualised (or at least in consistent units);
:func:`estimate_inputs` builds them from a panel of periodic returns, with
optional Ledoit-Wolf shrinkage of the covariance matrix.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "estimate_inputs",
    "efficient_frontier",
    "portfolio_stats",
    "FrontierResult",
    "FrontierPortfolio",
    "frontier_plot",
    "frontier_weights_plot",
]

_WEIGHT_TOL = 1e-9


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def _ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage towards a scaled identity.

    ``x`` is an (n, p) matrix of observations.  Returns the shrunk covariance
    (MLE scaling, ``1/n``) and the shrinkage intensity in ``[0, 1]``.
    """
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    mu = np.trace(s) / p
    target = mu * np.eye(p)
    d2 = float(np.sum((s - target) ** 2))
    if d2 <= 0.0:
        return s, 0.0
    # b_bar^2 = 1/n^2 * sum_k ||x_k x_k' - S||_F^2
    sq = xc**2
    b_bar2 = float(np.sum(sq.T @ sq) / n - np.sum(s**2)) / n
    b2 = min(b_bar2, d2)
    delta = b2 / d2
    return delta * target + (1.0 - delta) * s, float(delta)


def estimate_inputs(
    returns: pd.DataFrame,
    periods_per_year: float = 252,
    shrinkage: str | float | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Annualised expected returns and covariance from periodic returns.

    Parameters
    ----------
    returns : DataFrame
        Periodic (e.g. daily) simple returns, one column per asset.  Rows with
        any missing value are dropped so the covariance stays positive
        semi-definite.
    periods_per_year : float
        Annualisation factor (252 daily, 52 weekly, 12 monthly).
    shrinkage : None, "ledoit_wolf" or float
        ``None`` uses the sample covariance (``ddof=1``).  ``"ledoit_wolf"``
        shrinks towards a scaled identity with the Ledoit-Wolf optimal
        intensity.  A float in ``[0, 1]`` applies that fixed intensity towards
        the same target.

    Returns
    -------
    (mu, cov) : (Series, DataFrame)
        Annualised mean returns and covariance.  When shrinkage is used the
        intensity is stored in ``cov.attrs["shrinkage"]``.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame (one column per asset)")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    data = returns.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    data = data.dropna(how="any")
    n, p = data.shape
    if p < 1:
        raise ValueError("returns has no columns")
    if n < 2:
        raise ValueError("need at least 2 complete rows of returns")

    x = data.to_numpy(dtype=float)
    mu = pd.Series(x.mean(axis=0) * periods_per_year, index=data.columns)

    if shrinkage is None:
        s = np.cov(x, rowvar=False, ddof=1).reshape(p, p)
        delta = None
    elif isinstance(shrinkage, str):
        if shrinkage.lower().replace("-", "_") != "ledoit_wolf":
            raise ValueError("shrinkage must be None, 'ledoit_wolf' or a float")
        s, delta = _ledoit_wolf(x)
    else:
        delta = float(shrinkage)
        if not 0.0 <= delta <= 1.0:
            raise ValueError("shrinkage intensity must be in [0, 1]")
        xc = x - x.mean(axis=0)
        s_mle = xc.T @ xc / n
        target = np.trace(s_mle) / p * np.eye(p)
        s = delta * target + (1.0 - delta) * s_mle

    cov = pd.DataFrame(s * periods_per_year, index=data.columns, columns=data.columns)
    if delta is not None:
        cov.attrs["shrinkage"] = delta
    return mu, cov


def _validate(mu, cov) -> tuple[pd.Series, np.ndarray]:
    if isinstance(mu, pd.Series):
        mu_s = pd.to_numeric(mu, errors="coerce").astype(float)
    else:
        arr = np.asarray(mu, dtype=float).ravel()
        mu_s = pd.Series(arr, index=[f"asset_{i}" for i in range(arr.size)])
    names = list(mu_s.index)
    if len(set(names)) != len(names):
        raise ValueError("asset names must be unique")
    p = len(names)
    if p < 2:
        raise ValueError("need at least two assets for a frontier")

    if isinstance(cov, pd.DataFrame):
        missing = [a for a in names if a not in cov.index or a not in cov.columns]
        if missing:
            raise ValueError(f"cov is missing assets: {missing}")
        s = cov.loc[names, names].to_numpy(dtype=float)
    else:
        s = np.asarray(cov, dtype=float)
        if s.shape != (p, p):
            raise ValueError(f"cov must be {p}x{p}, got {s.shape}")

    if not np.all(np.isfinite(mu_s.to_numpy())) or not np.all(np.isfinite(s)):
        raise ValueError("expected returns and covariance must be finite")
    if not np.allclose(s, s.T, rtol=1e-8, atol=1e-12):
        raise ValueError("cov must be symmetric")
    eig = np.linalg.eigvalsh(s)
    if eig.min() <= 1e-12 * max(1.0, eig.max()):
        raise ValueError(
            "cov is singular or not positive definite (duplicate or perfectly "
            "correlated assets?) - consider estimate_inputs(..., shrinkage=...)"
        )
    return mu_s, s


def _parse_bounds(bounds, names: list[str]) -> np.ndarray | None:
    if bounds is None:
        return None
    p = len(names)
    if isinstance(bounds, Mapping):
        out = np.tile([0.0, 1.0], (p, 1))
        unknown = [k for k in bounds if k not in names]
        if unknown:
            raise ValueError(f"bounds given for unknown assets: {unknown}")
        for i, a in enumerate(names):
            if a in bounds:
                out[i] = bounds[a]
    else:
        arr = np.asarray(bounds, dtype=float)
        if arr.shape == (2,):
            out = np.tile(arr, (p, 1))
        elif arr.shape == (p, 2):
            out = arr.copy()
        else:
            raise ValueError(
                "bounds must be (lo, hi), one (lo, hi) per asset, or a dict"
            )
    out = out.astype(float)
    if np.any(np.isnan(out)):
        raise ValueError("bounds must not be NaN (use -inf/inf for no limit)")
    if np.any(out[:, 0] > out[:, 1]):
        raise ValueError("each lower bound must be <= its upper bound")
    if out[:, 0].sum() > 1 + 1e-12 or out[:, 1].sum() < 1 - 1e-12:
        raise ValueError(
            "bounds are infeasible: weights must sum to 1 but sum(lower) > 1 "
            "or sum(upper) < 1"
        )
    return out


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass
class FrontierPortfolio:
    """A single portfolio: weights plus its return, volatility and Sharpe."""

    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"FrontierPortfolio(return={self.expected_return:.4f}, "
            f"volatility={self.volatility:.4f}, sharpe={self.sharpe:.3f})"
        )


@dataclass
class FrontierResult:
    """Output of :func:`efficient_frontier`.

    Attributes
    ----------
    frontier : DataFrame
        One row per frontier point (ascending return): ``return``,
        ``volatility``, ``sharpe``.
    weights : DataFrame
        Weights of each frontier point (same index as ``frontier``).
    min_variance : FrontierPortfolio
    tangency : FrontierPortfolio or None
        Maximum-Sharpe portfolio.  ``None`` when no portfolio earns more than
        the risk-free rate.
    assets : DataFrame
        Each asset's ``return``, ``volatility`` and ``sharpe``.
    """

    frontier: pd.DataFrame
    weights: pd.DataFrame
    min_variance: FrontierPortfolio
    tangency: FrontierPortfolio | None
    assets: pd.DataFrame
    risk_free: float
    bounds: np.ndarray | None
    method: str
    _mu: pd.Series = field(repr=False, default=None)
    _cov: np.ndarray = field(repr=False, default=None)

    def efficiency(self, weights) -> dict:
        """How far a portfolio sits from this frontier.

        Returns a dict with the portfolio's ``return``, ``volatility`` and
        ``sharpe`` plus:

        * ``frontier_return_at_same_vol`` - best frontier return for the same
          volatility, and ``return_gap`` (that minus the portfolio's return);
        * ``frontier_vol_at_same_return`` - lowest frontier volatility that
          earns at least the same return, and ``vol_gap`` (portfolio vol minus
          that).

        Values are NaN when the portfolio lies outside the frontier's range.
        A portfolio that breaks the frontier's bounds (e.g. shorts against a
        long-only frontier) can sit above it, giving negative gaps.
        """
        stats = portfolio_stats(weights, self._mu, self._cov, self.risk_free)
        r, v = stats["return"], stats["volatility"]
        fr = self.frontier["return"].to_numpy()
        fv = self.frontier["volatility"].to_numpy()

        if v < fv[0] - 1e-12 or v > fv[-1] + 1e-12:
            ret_same_vol = np.nan
        else:
            ret_same_vol = float(np.interp(v, fv, fr))
        if r <= fr[0]:
            vol_same_ret = float(fv[0])
        elif r > fr[-1] + 1e-12:
            vol_same_ret = np.nan
        else:
            vol_same_ret = float(np.interp(r, fr, fv))
        stats.update(
            frontier_return_at_same_vol=ret_same_vol,
            return_gap=ret_same_vol - r,
            frontier_vol_at_same_return=vol_same_ret,
            vol_gap=v - vol_same_ret,
        )
        return stats

    def summary(self) -> str:
        lines = [
            f"Efficient frontier ({self.method}, {len(self.assets)} assets, "
            f"{len(self.frontier)} points)",
            f"  return range     {self.frontier['return'].iloc[0]:.2%} .. "
            f"{self.frontier['return'].iloc[-1]:.2%}",
            f"  min variance     return {self.min_variance.expected_return:.2%}, "
            f"vol {self.min_variance.volatility:.2%}",
        ]
        if self.tangency is not None:
            t = self.tangency
            lines.append(
                f"  max Sharpe       return {t.expected_return:.2%}, vol "
                f"{t.volatility:.2%}, Sharpe {t.sharpe:.2f} (rf {self.risk_free:.2%})"
            )
        else:
            lines.append(
                "  max Sharpe       none (no portfolio beats the risk-free rate)"
            )
        if self.tangency is not None:
            top = self.tangency.weights[self.tangency.weights.abs() > 1e-4]
            top = top.reindex(top.abs().sort_values(ascending=False).index)[:5]
            lines.append(
                "  tangency weights "
                + ", ".join(f"{k} {w:.1%}" for k, w in top.items())
            )
        return "\n".join(lines)


def portfolio_stats(weights, mu, cov, risk_free: float = 0.0) -> dict:
    """Expected return, volatility and Sharpe ratio of a weight vector.

    ``weights`` may be a Series/dict keyed by asset (missing assets get 0) or an
    array in the order of ``mu``.
    """
    if isinstance(mu, pd.Series):
        names = list(mu.index)
        mu_v = mu.to_numpy(dtype=float)
    else:
        mu_v = np.asarray(mu, dtype=float).ravel()
        names = None
    s = (
        cov.loc[names, names].to_numpy(float)
        if isinstance(cov, pd.DataFrame) and names
        else np.asarray(cov, dtype=float)
    )

    if isinstance(weights, (pd.Series, Mapping)):
        ws = pd.Series(weights, dtype=float)
        if names is None:
            raise ValueError("named weights need mu as a Series")
        unknown = [k for k in ws.index if k not in names]
        if unknown:
            raise ValueError(f"weights for unknown assets: {unknown}")
        w = ws.reindex(names).fillna(0.0).to_numpy()
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != mu_v.size:
            raise ValueError(f"expected {mu_v.size} weights, got {w.size}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")
    r = float(w @ mu_v)
    v = float(np.sqrt(max(w @ s @ w, 0.0)))
    sharpe = (r - risk_free) / v if v > 0 else np.nan
    return {"return": r, "volatility": v, "sharpe": sharpe}


# ---------------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------------


def _max_return_weights(mu: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact solution of max mu'w s.t. sum w = 1, lo <= w <= hi (greedy LP)."""
    w = b[:, 0].copy()
    w[~np.isfinite(w)] = 0.0  # pragma: no cover - guarded by caller
    budget = 1.0 - w.sum()
    for i in np.argsort(-mu, kind="stable"):
        if budget <= 0:
            break
        add = min(b[i, 1] - w[i], budget)
        w[i] += add
        budget -= add
    return w


def _min_return_weights(mu: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _max_return_weights(-mu, b)


def _slsqp(s, mu, b, target=None, x0=None):
    from scipy.optimize import minimize

    p = len(mu)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(p)}]
    if target is not None:
        cons.append(
            {"type": "eq", "fun": lambda w: w @ mu - target, "jac": lambda w: mu}
        )
    if x0 is None:
        x0 = np.clip(np.full(p, 1.0 / p), b[:, 0], b[:, 1])
    scale = 1.0 / max(np.abs(np.diag(s)).max(), 1e-300)
    res = minimize(
        lambda w: scale * (w @ s @ w),
        x0,
        jac=lambda w: 2.0 * scale * (s @ w),
        bounds=[tuple(r) for r in b],
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    w = np.clip(res.x, b[:, 0], b[:, 1])
    ok = res.success and abs(w.sum() - 1) < 1e-6
    if target is not None:
        ok = ok and abs(w @ mu - target) < 1e-6 * max(1.0, abs(target))
    return w, ok


def _max_sharpe_slsqp(s, mu, b, rf, x0):
    from scipy.optimize import minimize

    p = len(mu)

    def neg_sharpe(w):
        v = np.sqrt(max(w @ s @ w, 1e-300))
        return -(w @ mu - rf) / v

    res = minimize(
        neg_sharpe,
        x0,
        bounds=[tuple(r) for r in b],
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(p)}
        ],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w = np.clip(res.x, b[:, 0], b[:, 1])
    return w, res.success and abs(w.sum() - 1) < 1e-6


def _point(w, mu_s: pd.Series, s, rf) -> FrontierPortfolio:
    w = np.where(np.abs(w) < _WEIGHT_TOL, 0.0, w)
    st = portfolio_stats(w, mu_s.to_numpy(), s, rf)
    return FrontierPortfolio(
        pd.Series(w, index=mu_s.index, name="weight"),
        st["return"],
        st["volatility"],
        st["sharpe"],
    )


def efficient_frontier(
    mu,
    cov,
    risk_free: float = 0.0,
    bounds=(0.0, 1.0),
    n_points: int = 50,
    max_return: float | None = None,
) -> FrontierResult:
    """Compute the mean-variance efficient frontier.

    Parameters
    ----------
    mu : Series or array
        Expected returns per asset.
    cov : DataFrame or array
        Covariance matrix (must be positive definite).
    risk_free : float
        Risk-free rate used for Sharpe ratios, the tangency portfolio and the
        capital market line.
    bounds : (lo, hi), sequence of (lo, hi), dict, or None
        Weight limits.  Default ``(0, 1)`` is long-only.  A dict maps asset ->
        (lo, hi); unlisted assets get ``(0, 1)``.  ``None`` allows unlimited
        long and short positions and uses the exact closed-form solution.
    n_points : int
        Number of frontier points from the minimum-variance portfolio upwards.
    max_return : float, optional
        Highest target return.  Defaults to the highest attainable return under
        the bounds, or to the best single asset's return when ``bounds=None``
        (the unconstrained frontier is unbounded).

    Returns
    -------
    FrontierResult
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    mu_s, s = _validate(mu, cov)
    names = list(mu_s.index)
    m = mu_s.to_numpy()
    b = _parse_bounds(bounds, names)
    rf = float(risk_free)

    asset_vol = np.sqrt(np.diag(s))
    assets = pd.DataFrame(
        {"return": m, "volatility": asset_vol, "sharpe": (m - rf) / asset_vol},
        index=mu_s.index,
    )

    if b is None:
        method = "closed_form"
        inv = np.linalg.inv(s)
        one = np.ones(len(m))
        a_ = one @ inv @ one
        b_ = one @ inv @ m
        c_ = m @ inv @ m
        d_ = a_ * c_ - b_**2
        w_mv = inv @ one / a_
        r_mv = b_ / a_
        if d_ <= 1e-14 * max(1.0, a_ * c_):
            # all expected returns equal: the frontier collapses to one point
            targets = np.array([r_mv])
        else:
            hi = float(m.max()) if max_return is None else float(max_return)
            if hi <= r_mv:
                raise ValueError(
                    f"max_return {hi:.6g} is not above the minimum-variance return "
                    f"{r_mv:.6g}"
                )
            targets = np.linspace(r_mv, hi, n_points)
        rows = []
        for r in targets:
            if targets.size == 1:
                rows.append(w_mv)
                continue
            lam = (c_ - b_ * r) / d_
            gam = (a_ * r - b_) / d_
            rows.append(inv @ (lam * one + gam * m))
        W = np.vstack(rows)
        min_var = _point(w_mv, mu_s, s, rf)
        denom = one @ inv @ (m - rf)
        if denom > 0 and r_mv > rf:
            tangency = _point(inv @ (m - rf) / denom, mu_s, s, rf)
        else:
            tangency = None
    else:
        method = "slsqp"
        if np.any(~np.isfinite(b)):
            raise ValueError(
                "infinite bounds are only supported via bounds=None (closed form)"
            )
        w_mv, ok = _slsqp(s, m, b)
        if not ok:
            raise RuntimeError("minimum-variance optimisation did not converge")
        r_mv = float(w_mv @ m)
        w_hi = _max_return_weights(m, b)
        r_top = float(w_hi @ m)
        hi = r_top if max_return is None else min(float(max_return), r_top)
        if max_return is not None and float(max_return) > r_top + 1e-12:
            warnings.warn(
                f"max_return {max_return:.6g} is not attainable under the bounds; "
                f"capped at {r_top:.6g}",
                stacklevel=2,
            )
        if hi <= r_mv + 1e-12:
            targets = np.array([r_mv])
            W = w_mv[None, :]
        else:
            targets = np.linspace(r_mv, hi, n_points)
            rows = [w_mv]
            x0 = w_mv
            failed = 0
            for r in targets[1:-1]:
                w, ok = _slsqp(s, m, b, target=r, x0=x0)
                if not ok:
                    # cold restart before giving up on this point
                    w, ok = _slsqp(s, m, b, target=r)
                if not ok:
                    failed += 1
                rows.append(w)
                x0 = w
            if max_return is None:
                # the top point is the unique LP optimum when returns are distinct,
                # but polish it in case several portfolios tie on return
                w_end, ok = _slsqp(s, m, b, target=hi, x0=w_hi)
                rows.append(w_end if ok else w_hi)
            else:
                w_end, ok = _slsqp(s, m, b, target=hi, x0=x0)
                failed += not ok
                rows.append(w_end)
            if failed:
                warnings.warn(
                    f"{failed} frontier point(s) did not fully converge",
                    RuntimeWarning,
                    stacklevel=2,
                )
            W = np.vstack(rows)
        min_var = _point(w_mv, mu_s, s, rf)

        tangency = None
        if r_top > rf:
            # start from the best grid point, then polish
            vols = np.sqrt(np.einsum("ij,jk,ik->i", W, s, W))
            sh = (W @ m - rf) / vols
            start = W[int(np.nanargmax(sh))]
            w_t, ok = _max_sharpe_slsqp(s, m, b, rf, start)
            cand = _point(w_t, mu_s, s, rf)
            grid_best = _point(start, mu_s, s, rf)
            tangency = cand if ok and cand.sharpe >= grid_best.sharpe else grid_best
            if tangency.expected_return <= rf:
                tangency = None

    W = np.where(np.abs(W) < _WEIGHT_TOL, 0.0, W)
    rets = W @ m
    vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", W, s, W), 0.0))
    frontier = pd.DataFrame(
        {"return": rets, "volatility": vols, "sharpe": (rets - rf) / vols}
    )
    weights = pd.DataFrame(W, columns=mu_s.index)
    return FrontierResult(
        frontier=frontier,
        weights=weights,
        min_variance=min_var,
        tangency=tangency,
        assets=assets,
        risk_free=rf,
        bounds=b,
        method=method,
        _mu=mu_s,
        _cov=s,
    )


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _fmt_pct(ax):
    from matplotlib.ticker import PercentFormatter

    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def frontier_plot(
    result: FrontierResult,
    ax=None,
    show_assets: bool = True,
    show_cml: bool = True,
    show_min_variance: bool = True,
    show_tangency: bool = True,
    portfolios: Mapping | None = None,
    color_by_sharpe: bool = False,
    title: str | None = "Efficient frontier",
    percent: bool = True,
):
    """Plot the efficient frontier in volatility / return space.

    Parameters
    ----------
    result : FrontierResult
    ax : matplotlib Axes, optional
    show_assets : bool
        Scatter and label the individual assets.
    show_cml : bool
        Draw the capital market line from the risk-free rate through the
        tangency portfolio (when one exists).
    show_min_variance, show_tangency : bool
        Mark those portfolios.
    portfolios : dict, optional
        ``{name: weights}`` of existing portfolios to mark, each with an arrow
        to the frontier portfolio of the same volatility.
    color_by_sharpe : bool
        Colour the frontier points by Sharpe ratio instead of a single line.
    percent : bool
        Format axes as percentages.

    Returns
    -------
    (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.figure
    fr = result.frontier
    if color_by_sharpe and len(fr) > 1:
        sc = ax.scatter(
            fr["volatility"],
            fr["return"],
            c=fr["sharpe"],
            cmap="viridis",
            s=18,
            zorder=3,
        )
        fig.colorbar(sc, ax=ax, label="Sharpe ratio")
    else:
        ax.plot(
            fr["volatility"],
            fr["return"],
            color="#1f4e79",
            lw=2.2,
            marker=None,
            label="Efficient frontier",
            zorder=3,
        )

    if show_assets:
        a = result.assets
        ax.scatter(
            a["volatility"],
            a["return"],
            color="#7f7f7f",
            s=28,
            zorder=4,
            label="Assets",
        )
        for name, row in a.iterrows():
            ax.annotate(
                str(name),
                (row["volatility"], row["return"]),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=8,
                color="#404040",
            )

    if show_min_variance:
        mv = result.min_variance
        ax.scatter(
            [mv.volatility],
            [mv.expected_return],
            marker="D",
            s=60,
            color="#2ca02c",
            zorder=5,
            label="Minimum variance",
        )

    t = result.tangency
    if show_cml and t is not None:
        xmax = max(fr["volatility"].max(), result.assets["volatility"].max()) * 1.05
        xs = np.array([0.0, xmax])
        ax.plot(
            xs,
            result.risk_free + t.sharpe * xs,
            ls="--",
            color="#d62728",
            lw=1.2,
            label=f"Capital market line (Sharpe {t.sharpe:.2f})",
            zorder=2,
        )
    if show_tangency and t is not None:
        ax.scatter(
            [t.volatility],
            [t.expected_return],
            marker="*",
            s=180,
            color="#d62728",
            zorder=6,
            label="Max Sharpe",
        )

    if portfolios:
        for name, w in portfolios.items():
            e = result.efficiency(w)
            ax.scatter(
                [e["volatility"]],
                [e["return"]],
                marker="o",
                s=50,
                facecolor="white",
                edgecolor="#9467bd",
                lw=1.8,
                zorder=6,
            )
            ax.annotate(
                str(name),
                (e["volatility"], e["return"]),
                textcoords="offset points",
                xytext=(5, -10),
                fontsize=8,
                color="#9467bd",
            )
            if np.isfinite(e["frontier_return_at_same_vol"]):
                ax.annotate(
                    "",
                    xy=(e["volatility"], e["frontier_return_at_same_vol"]),
                    xytext=(e["volatility"], e["return"]),
                    arrowprops={"arrowstyle": "->", "color": "#9467bd", "lw": 1},
                )

    ax.set_xlabel("Volatility")
    ax.set_ylabel("Expected return")
    ax.set_xlim(left=0)
    if percent:
        _fmt_pct(ax)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8, frameon=False)
    return fig, ax


def frontier_weights_plot(
    result: FrontierResult,
    ax=None,
    x: str = "volatility",
    title: str | None = "Frontier weights",
    percent: bool = True,
    min_weight: float = 0.0,
):
    """Weight transition map: how allocations change along the frontier.

    Long-only frontiers are drawn as a stacked area (weights sum to 100% at
    every point).  When any weight is negative a stacked area is misleading, so
    one line per asset is drawn instead.

    Parameters
    ----------
    x : "volatility" or "return"
        Frontier coordinate on the x-axis.
    min_weight : float
        Assets whose absolute weight never exceeds this are folded into
        "Other".
    """
    if x not in ("volatility", "return"):
        raise ValueError("x must be 'volatility' or 'return'")
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))
    else:
        fig = ax.figure
    W = result.weights.copy()
    xs = result.frontier[x].to_numpy()
    if min_weight > 0:
        small = [c for c in W.columns if W[c].abs().max() <= min_weight]
        if small:
            other = W[small].sum(axis=1)
            W = W.drop(columns=small)
            W["Other"] = other
    stacked = bool((W.to_numpy() >= -1e-9).all())
    if stacked:
        ax.stackplot(xs, W.T.to_numpy(), labels=list(W.columns), alpha=0.85)
        ax.set_ylim(0, 1)
    else:
        for c in W.columns:
            ax.plot(xs, W[c], label=str(c), lw=1.6)
        ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Volatility" if x == "volatility" else "Expected return")
    ax.set_ylabel("Weight")
    if percent:
        _fmt_pct(ax)
    if result.tangency is not None:
        tx = (
            result.tangency.volatility
            if x == "volatility"
            else result.tangency.expected_return
        )
        ax.axvline(tx, color="black", ls=":", lw=1)
    if title:
        ax.set_title(title)
    ax.margins(x=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)
    return fig, ax
