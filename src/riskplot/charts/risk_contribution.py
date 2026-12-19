"""Portfolio risk decomposition: Euler risk contributions and risk budgets.

A portfolio's capital weights rarely describe where its risk comes from: a 10%
allocation to a volatile, highly correlated asset can carry a third of the
portfolio's volatility, and a hedge carries *negative* risk. For any risk
measure that is homogeneous of degree one in the weights, Euler's theorem splits
the total exactly into per-position contributions::

    R(w) = sum_i w_i * dR/dw_i

This module computes those contributions for volatility, Value-at-Risk and
Expected Shortfall, either parametrically (Gaussian, from a covariance matrix)
or historically (from a matrix of return scenarios), solves for risk-parity /
risk-budget weights, and draws the classic "weight vs. risk share" bar chart.

Functions
---------
risk_contributions
    Per-position weight, marginal risk, contribution and share of total risk.
risk_parity_weights
    Long-only weights whose risk contributions match a budget (equal by default).
risk_contribution_chart
    Horizontal bars of risk share next to capital share, with optional budget
    markers; hedges (negative contributions) drawn on the other side of zero.

Conventions: returns are simple per-period returns; VaR and ES are reported as
positive *losses* at confidence ``alpha`` (e.g. ``0.99``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "risk_contributions",
    "risk_parity_weights",
    "risk_contribution_chart",
]

_MEASURES = ("volatility", "var", "es")
_METHODS = ("parametric", "historical")


# ----------------------------------------------------------------------------
# input handling
# ----------------------------------------------------------------------------
def _weights_vector(weights: Any) -> tuple[np.ndarray, list | None]:
    if isinstance(weights, Mapping):
        names = list(weights.keys())
        w = np.asarray([weights[k] for k in names], dtype=float)
    elif isinstance(weights, pd.Series):
        names = list(weights.index)
        w = weights.to_numpy(dtype=float)
    else:
        names = None
        w = np.asarray(weights, dtype=float).ravel()
    if w.size == 0:
        raise ValueError("weights is empty")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain NaN or infinite values")
    return w, names


def _cov_matrix(cov: Any, n: int, names: list | None) -> tuple[np.ndarray, list | None]:
    if isinstance(cov, pd.DataFrame):
        if names is not None and set(names) <= set(cov.columns):
            cov = cov.loc[names, names]
        cov_names = list(cov.columns)
        c = cov.to_numpy(dtype=float)
    else:
        cov_names = None
        c = np.asarray(cov, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError(f"cov must be a square matrix, got shape {c.shape}")
    if c.shape[0] != n:
        raise ValueError(f"cov is {c.shape[0]}x{c.shape[0]} but there are {n} weights")
    if not np.all(np.isfinite(c)):
        raise ValueError("cov contains NaN or infinite values")
    scale = max(float(np.abs(c).max()), 1e-300)
    if not np.allclose(c, c.T, atol=1e-10 * scale, rtol=1e-8):
        raise ValueError("cov must be symmetric")
    c = 0.5 * (c + c.T)
    if np.linalg.eigvalsh(c).min() < -1e-8 * scale:
        raise ValueError("cov must be positive semi-definite")
    return c, cov_names


def _returns_matrix(
    returns: Any, n: int, names: list | None
) -> tuple[np.ndarray, list | None]:
    if isinstance(returns, pd.DataFrame):
        if names is not None and set(names) <= set(returns.columns):
            returns = returns.loc[:, names]
        ret_names = list(returns.columns)
        r = returns.to_numpy(dtype=float)
    else:
        ret_names = None
        r = np.asarray(returns, dtype=float)
        if r.ndim == 1:
            r = r[:, None]
    if r.ndim != 2 or r.shape[1] != n:
        raise ValueError(
            f"returns must have one column per weight ({n}), got shape {r.shape}"
        )
    bad = ~np.all(np.isfinite(r), axis=1)
    if bad.any():
        warnings.warn(
            f"dropped {int(bad.sum())} return scenario(s) containing NaN/inf",
            UserWarning,
            stacklevel=3,
        )
        r = r[~bad]
    if r.shape[0] < 2:
        raise ValueError("need at least 2 complete return scenarios")
    return r, ret_names


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.5 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [0.5, 1), got {alpha}")
    return alpha


# ----------------------------------------------------------------------------
# decomposition
# ----------------------------------------------------------------------------
def risk_contributions(
    weights: Any,
    cov: Any = None,
    *,
    returns: Any = None,
    measure: str = "volatility",
    alpha: float = 0.99,
    method: str | None = None,
    mean: Any = None,
    window: int | None = None,
) -> pd.DataFrame:
    """Euler decomposition of portfolio risk into per-position contributions.

    Parameters
    ----------
    weights : array-like, pandas.Series or mapping
        Position weights (fractions of capital; shorts negative). Names are
        taken from the Series index / mapping keys, else from ``cov`` or
        ``returns`` columns, else ``asset_0..``.
    cov : array-like or pandas.DataFrame, optional
        Covariance matrix of asset returns (parametric method). A DataFrame is
        re-ordered to the weight names when they match its columns.
    returns : array-like or pandas.DataFrame, optional
        Return scenarios, one row per period/simulation and one column per asset
        (historical method, or the source of the sample covariance/mean when
        ``cov`` is omitted). Rows with NaN are dropped with a warning.
    measure : {"volatility", "var", "es"}
        Risk measure: standard deviation of portfolio return, Value-at-Risk or
        Expected Shortfall (both as positive losses).
    alpha : float
        Confidence level for VaR/ES, in ``[0.5, 1)``.
    method : {"parametric", "historical"}, optional
        Gaussian closed form from ``cov`` (and ``mean``), or empirical from the
        ``returns`` scenarios. Defaults to historical when ``returns`` is given
        and ``measure`` is VaR/ES, else parametric. Volatility is always
        parametric (from ``cov`` or the sample covariance of ``returns``).
    mean : array-like, optional
        Expected asset returns for parametric VaR/ES (default: the sample mean
        of ``returns`` if given, else zero).
    window : int, optional
        Historical VaR only: number of scenarios either side of the VaR scenario
        averaged to estimate each position's loss *at* the VaR (default
        ``max(1, round(0.005 * n))``). Contributions are rescaled to add up to
        the portfolio VaR; ES contributions are exact without any window.

    Returns
    -------
    pandas.DataFrame
        One row per position with columns ``weight``, ``marginal`` (dR/dw_i),
        ``contribution`` (w_i * dR/dw_i; sums to the total) and
        ``pct_contribution`` (share of the total). ``attrs`` holds ``total``,
        ``measure``, ``method``, ``alpha`` and, for volatility,
        ``diversification_ratio`` (sum of w_i * sigma_i over sigma_p).

    Raises
    ------
    ValueError
        On unknown ``measure``/``method``, mismatched shapes, a non-symmetric or
        indefinite covariance, missing inputs, or ``alpha`` out of range.
    """
    measure = str(measure).lower()
    if measure not in _MEASURES:
        raise ValueError(f"measure must be one of {_MEASURES}, got {measure!r}")
    if cov is None and returns is None:
        raise ValueError(
            "provide cov (parametric) or returns (historical / sample estimates)"
        )
    if method is None:
        method = (
            "historical"
            if returns is not None and measure != "volatility"
            else "parametric"
        )
    method = str(method).lower()
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if method == "historical" and returns is None:
        raise ValueError("method='historical' needs returns scenarios")
    if measure == "volatility":
        method = "parametric"
    if measure != "volatility":
        alpha = _check_alpha(alpha)

    w, names = _weights_vector(weights)
    n = w.size
    r = None
    if returns is not None:
        r, ret_names = _returns_matrix(returns, n, names)
        names = names or ret_names
    if method == "parametric":
        if cov is not None:
            c, cov_names = _cov_matrix(cov, n, names)
            names = names or cov_names
        else:
            c = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
        if mean is not None:
            mu = np.asarray(mean, dtype=float).ravel()
            if mu.size != n:
                raise ValueError(
                    f"mean has {mu.size} entries but there are {n} weights"
                )
        elif r is not None and measure != "volatility":
            mu = r.mean(axis=0)
        else:
            mu = np.zeros(n)
        contrib, total, extra = _parametric(w, c, mu, measure, alpha)
    else:
        contrib, total, extra = _historical(w, r, measure, alpha, window)

    names = list(names) if names is not None else [f"asset_{i}" for i in range(n)]
    with np.errstate(divide="ignore", invalid="ignore"):
        marginal = np.where(w != 0, contrib / np.where(w != 0, w, 1.0), np.nan)
        if method == "parametric":
            marginal = extra.pop("marginal")
        pct = contrib / total if total != 0 else np.full(n, np.nan)
    frame = pd.DataFrame(
        {
            "weight": w,
            "marginal": marginal,
            "contribution": contrib,
            "pct_contribution": pct,
        },
        index=pd.Index(names, name="asset"),
    )
    frame.attrs.update(
        {
            "total": float(total),
            "measure": measure,
            "method": method,
            "alpha": float(alpha) if measure != "volatility" else None,
        }
    )
    frame.attrs.update(extra)
    return frame


def _parametric(w, c, mu, measure, alpha):
    cw = c @ w
    sigma = math.sqrt(max(float(w @ cw), 0.0))
    extra: dict[str, Any] = {}
    if sigma == 0.0:
        warnings.warn(
            "portfolio volatility is zero; risk shares are undefined",
            UserWarning,
            stacklevel=3,
        )
        d_sigma = np.zeros_like(w)
    else:
        d_sigma = cw / sigma
    if measure == "volatility":
        marginal = d_sigma
        total = sigma
        asset_sigma = np.sqrt(np.clip(np.diag(c), 0.0, None))
        extra["diversification_ratio"] = (
            float(w @ asset_sigma / sigma) if sigma > 0 else float("nan")
        )
    else:
        z = stats.norm.ppf(alpha)
        k = z if measure == "var" else stats.norm.pdf(z) / (1.0 - alpha)
        marginal = -mu + k * d_sigma
        total = float(-(w @ mu) + k * sigma)
    extra["marginal"] = marginal
    return w * marginal, float(total), extra


def _historical(w, r, measure, alpha, window):
    pos_loss = -(r * w)  # per-position loss in each scenario
    loss = pos_loss.sum(axis=1)
    n = loss.size
    order = np.argsort(-loss, kind="stable")  # worst first
    m = max(1, int(math.ceil(n * (1.0 - alpha) - 1e-12)))
    extra: dict[str, Any] = {"n_scenarios": int(n), "tail_scenarios": int(m)}
    if measure == "es":
        tail = order[:m]
        contrib = pos_loss[tail].mean(axis=0)
        return contrib, float(loss[tail].mean()), extra

    var = float(loss[order[m - 1]])
    h = int(window) if window is not None else max(1, int(round(0.005 * n)))
    if h < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    lo, hi = max(0, m - 1 - h), min(n, m + h)
    near = order[lo:hi]
    raw = pos_loss[near].mean(axis=0)
    raw_total = float(raw.sum())
    extra["window"] = h
    if raw_total != 0 and np.sign(raw_total) == np.sign(var) and var != 0:
        contrib = raw * (var / raw_total)
        extra["rescale"] = var / raw_total
    else:
        contrib = raw
        extra["rescale"] = 1.0
    return contrib, var, extra


# ----------------------------------------------------------------------------
# risk parity
# ----------------------------------------------------------------------------
def risk_parity_weights(
    cov: Any,
    budget: Any = None,
    *,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> pd.Series:
    """Long-only weights whose volatility contributions match a risk budget.

    Solves ``min_y 0.5 y'Cy - sum_i b_i log y_i`` by cyclical coordinate descent
    (each coordinate has a closed-form root; Griveau-Billion, Richard & Roncalli,
    2013) and normalizes ``w = y / sum(y)``. At the optimum
    ``w_i (Cw)_i / (w'Cw) = b_i``.

    Parameters
    ----------
    cov : array-like or pandas.DataFrame
        Positive-definite covariance matrix.
    budget : array-like, pandas.Series or mapping, optional
        Target risk shares (positive; normalized to sum to one). Equal risk
        contribution when omitted.
    tol : float
        Convergence tolerance on the largest absolute gap between realized and
        target risk shares.
    max_iter : int
        Maximum number of full coordinate sweeps.

    Returns
    -------
    pandas.Series
        Weights summing to one, indexed by the covariance column names.
        ``attrs`` holds ``iterations`` and ``max_share_error``.

    Raises
    ------
    ValueError
        If ``cov`` is not a valid covariance matrix, has a zero-variance asset,
        or the budget is not strictly positive / the right length.
    """
    if isinstance(cov, pd.DataFrame):
        names = list(cov.columns)
    else:
        names = None
    c, _ = _cov_matrix(cov, np.asarray(cov).shape[0], names)
    n = c.shape[0]
    if names is None:
        names = [f"asset_{i}" for i in range(n)]
    diag = np.diag(c)
    if np.any(diag <= 0):
        raise ValueError("every asset needs positive variance for risk parity")
    if budget is None:
        b = np.full(n, 1.0 / n)
    else:
        if isinstance(budget, Mapping):
            budget = pd.Series(budget)
        if isinstance(budget, pd.Series) and set(budget.index) == set(names):
            budget = budget.loc[names]
        b = np.asarray(budget, dtype=float).ravel()
        if b.size != n:
            raise ValueError(f"budget has {b.size} entries but cov has {n} assets")
        if not np.all(np.isfinite(b)) or np.any(b <= 0):
            raise ValueError("budget entries must be finite and strictly positive")
        b = b / b.sum()

    y = 1.0 / np.sqrt(diag)  # inverse-vol start
    y *= 1.0 / math.sqrt(float(y @ c @ y))
    err = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        for i in range(n):
            off = float(c[i] @ y - c[i, i] * y[i])
            y[i] = (-off + math.sqrt(off * off + 4.0 * c[i, i] * b[i])) / (
                2.0 * c[i, i]
            )
        w = y / y.sum()
        cw = c @ w
        share = w * cw / float(w @ cw)
        err = float(np.abs(share - b).max())
        if err <= tol:
            break
    else:
        warnings.warn(
            f"risk_parity_weights did not converge in {max_iter} sweeps (max error {err:.2e})",
            RuntimeWarning,
            stacklevel=2,
        )
    out = pd.Series(y / y.sum(), index=pd.Index(names, name="asset"), name="weight")
    out.attrs.update({"iterations": it, "max_share_error": err})
    return out


# ----------------------------------------------------------------------------
# chart
# ----------------------------------------------------------------------------
_MEASURE_LABEL = {"volatility": "Volatility", "var": "VaR", "es": "Expected Shortfall"}


def risk_contribution_chart(
    decomposition: pd.DataFrame,
    *,
    budget: Any = None,
    show_weights: bool = True,
    sort: bool = True,
    labels: bool = True,
    ax: Any = None,
    title: str | None = None,
    risk_color: str = "#D55E00",
    hedge_color: str = "#0072B2",
    weight_color: str = "#9E9E9E",
    figsize: tuple[float, float] | None = None,
):
    """Bar chart of each position's share of risk next to its share of capital.

    Parameters
    ----------
    decomposition : pandas.DataFrame
        Output of :func:`risk_contributions`, or any frame with a
        ``contribution`` column (and optionally ``weight``) indexed by asset.
    budget : array-like, pandas.Series or mapping, optional
        Target risk shares, drawn as black tick marks (normalized to sum to 1).
    show_weights : bool
        Draw capital-weight shares as thin grey bars under the risk bars.
    sort : bool
        Order positions by risk share, largest at the top.
    labels : bool
        Print the risk share at the end of each bar.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created when omitted.
    title : str, optional
        Title; defaults to "<measure> contributions (total ...)".
    risk_color, hedge_color, weight_color : str
        Colours for positive risk shares, negative (hedging) shares and weights.
    figsize : tuple, optional
        Figure size when a new figure is created.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
        ``ax.risk_decomposition`` holds the plotted table (with ``risk_share``,
        ``weight_share`` and ``budget`` columns as drawn).

    Raises
    ------
    ValueError
        If ``decomposition`` has no ``contribution`` column or is empty.
    """
    if (
        not isinstance(decomposition, pd.DataFrame)
        or "contribution" not in decomposition
    ):
        raise ValueError(
            "decomposition must be a DataFrame with a 'contribution' column"
        )
    table = decomposition.copy()
    table = table[np.isfinite(table["contribution"].to_numpy(dtype=float))]
    if table.empty:
        raise ValueError("decomposition has no finite contributions to plot")
    total = float(decomposition.attrs.get("total", table["contribution"].sum()))
    contrib = table["contribution"].to_numpy(dtype=float)
    table["risk_share"] = contrib / total if total != 0 else np.nan
    if "weight" in table:
        w = table["weight"].to_numpy(dtype=float)
        denom = w.sum() if w.sum() > 0 else np.abs(w).sum()
        table["weight_share"] = w / denom if denom else np.nan
    else:
        table["weight_share"] = np.nan
    if budget is not None:
        if isinstance(budget, Mapping):
            budget = pd.Series(budget)
        if isinstance(budget, pd.Series):
            missing = set(table.index) - set(budget.index)
            if missing:
                raise ValueError(
                    f"budget is missing assets: {sorted(map(str, missing))}"
                )
            b = budget.loc[table.index].to_numpy(dtype=float)
        else:
            b = np.asarray(budget, dtype=float).ravel()
            if b.size != len(table):
                raise ValueError(
                    f"budget has {b.size} entries but {len(table)} assets are drawn"
                )
        table["budget"] = b / b.sum()
    if sort:
        table = table.sort_values("risk_share", ascending=True, kind="stable")

    if ax is None:
        height = figsize[1] if figsize else max(3.0, 0.45 * len(table) + 1.5)
        fig, ax = plt.subplots(figsize=figsize or (7.5, height))
    else:
        fig = ax.figure
    y = np.arange(len(table))
    share = table["risk_share"].to_numpy(dtype=float)
    colors = [hedge_color if s < 0 else risk_color for s in share]
    bar_h = 0.62
    if show_weights and table["weight_share"].notna().any():
        ax.barh(
            y - bar_h / 4,
            table["weight_share"].to_numpy(dtype=float),
            height=bar_h / 2.2,
            color=weight_color,
            alpha=0.55,
            label="Share of capital",
            zorder=2,
        )
        risk_y, risk_h = y + bar_h / 6, bar_h / 1.6
    else:
        risk_y, risk_h = y, bar_h
    ax.barh(risk_y, share, height=risk_h, color=colors, zorder=3)
    if "budget" in table:
        ax.scatter(
            table["budget"],
            risk_y,
            marker="|",
            s=260,
            linewidths=2.2,
            color="black",
            label="Risk budget",
            zorder=4,
        )
    ax.axvline(0, color="black", linewidth=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([str(i) for i in table.index])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of total")
    if labels:
        span = np.nanmax(
            np.abs(np.r_[share, table["weight_share"].fillna(0).to_numpy()])
        )
        pad = 0.01 * (span if np.isfinite(span) and span > 0 else 1.0)
        for yi, s in zip(risk_y, share):
            if np.isfinite(s):
                ax.text(
                    s + (pad if s >= 0 else -pad),
                    yi,
                    f"{s:.1%}",
                    va="center",
                    ha="left" if s >= 0 else "right",
                    fontsize=8,
                    zorder=5,
                )
        lo, hi = ax.get_xlim()
        ax.set_xlim(
            lo - (0.08 * (hi - lo) if (share < 0).any() else 0), hi + 0.08 * (hi - lo)
        )
    if title is None:
        measure = decomposition.attrs.get("measure")
        name = _MEASURE_LABEL.get(measure, "Risk")
        if measure in ("var", "es") and decomposition.attrs.get("alpha") is not None:
            name = f"{round(decomposition.attrs['alpha'] * 100, 2):g}% {name}"
        title = f"{name} contributions (total {total:.4g})"
        dr = decomposition.attrs.get("diversification_ratio")
        if dr is not None and np.isfinite(dr):
            title += f", diversification ratio {dr:.2f}"
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3, zorder=0)
    # Explicit handles: a multi-coloured barh would otherwise lend the legend
    # the colour of whichever bar happens to be drawn first.
    from matplotlib.patches import Patch

    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(color=risk_color, label="Share of risk"))
    if (share < 0).any():
        handles.append(Patch(color=hedge_color, label="Hedge (reduces risk)"))
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=False)
    ax.risk_decomposition = table
    return fig, ax
