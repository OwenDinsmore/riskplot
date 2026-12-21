"""Returns-based style analysis (Sharpe 1992).

What does a fund actually hold?  Without its positions, the classic answer is
to regress the fund's returns on the returns of a handful of asset-class or
style indexes, constraining the coefficients to be non-negative and to sum to
one so they read as a portfolio: "this fund behaves like 60% large-cap value,
30% small-cap growth and 10% T-bills".  The fitted *style portfolio* is the
passive mix the manager could be replaced by; what is left over is the
manager's **selection** return.

Sharpe's decomposition:

* ``R² = 1 - Var(selection) / Var(fund)`` - the share of return variance the
  style mix explains (**style share**); ``1 - R²`` is the **selection share**,
* selection return = fund return - style portfolio return, reported as an
  annualised mean (the manager's value added relative to the passive mix) and
  an annualised standard deviation (the tracking error against that mix).

Like Sharpe, the weights minimise the *variance* of the selection return (not
its sum of squares), so a constant per-period alpha does not distort the mix.

Functions:

* :func:`style_analysis` - one fit, with optional moving-block bootstrap
  confidence intervals for the weights and R²,
* :func:`rolling_style` - weights re-estimated on a rolling window, plus the
  *out-of-sample* selection return of each next period against the mix
  estimated from the window before it (Sharpe's recommended test of skill,
  free of look-ahead),
* :func:`style_weights_plot` - bar chart of the weights with bootstrap
  intervals and the R² / selection / tracking-error statistics,
* :func:`rolling_style_plot` - stacked-area style drift over time with the
  rolling R² underneath,
* :func:`style_fit_plot` - growth of the fund vs its style portfolio and the
  cumulative selection return.

Conventions
-----------
``fund`` is a Series of simple periodic returns (0.01 = +1%); ``styles`` is a
DataFrame of style-index returns with one column per style, on the same
frequency.  The two are aligned on their index and rows with any missing value
are dropped.  Annualisation uses ``periods_per_year`` (inferred from a
DatetimeIndex when not given).

``constraint`` selects the model:

* ``"long_only"`` (default) - weights ``>= 0`` and summing to 1 (Sharpe's
  strong form), solved exactly by an active-set quadratic program,
* ``"sum_to_one"`` - weights sum to 1 but may be negative (semi-strong form),
* ``"none"`` - ordinary least squares with an intercept (weak form; weights
  are betas and need not sum to 1).

References
----------
Sharpe, W. F. (1992). Asset allocation: Management style and performance
measurement. Journal of Portfolio Management 18(2), 7-19.
Lobosco, A. and DiBartolomeo, D. (1997). Approximating the confidence
intervals for Sharpe style weights. Financial Analysts Journal 53(4).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "solve_style_weights",
    "style_analysis",
    "StyleResult",
    "rolling_style",
    "RollingStyle",
    "style_weights_plot",
    "rolling_style_plot",
    "style_fit_plot",
]

_CONSTRAINTS = ("long_only", "sum_to_one", "none")


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


def _kkt_solve(Q: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Minimise ½wᵀQw - cᵀw subject to 1ᵀw = 1 (no bounds)."""
    k = len(c)
    kkt = np.zeros((k + 1, k + 1))
    kkt[:k, :k] = Q
    kkt[:k, k] = 1.0
    kkt[k, :k] = 1.0
    rhs = np.append(c, 1.0)
    try:
        sol = np.linalg.solve(kkt, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
    return sol[:k]


def _long_only_qp(Q: np.ndarray, c: np.ndarray, max_iter: int = 500) -> np.ndarray:
    """Primal active-set method for min ½wᵀQw - cᵀw, 1ᵀw = 1, w >= 0.

    ``Q`` must be symmetric positive definite (the caller adds a tiny ridge).
    Starts from equal weights, which is feasible, and terminates at the exact
    KKT point in finitely many steps.
    """
    k = len(c)
    w = np.full(k, 1.0 / k)
    free = np.ones(k, dtype=bool)
    scale = max(float(np.max(np.abs(np.diag(Q)))), 1e-300)
    tol = 1e-12
    for _ in range(max_iter):
        idx = np.flatnonzero(free)
        target = np.zeros(k)
        target[idx] = _kkt_solve(Q[np.ix_(idx, idx)], c[idx])
        step = target - w
        if np.max(np.abs(step)) <= 1e-13:
            # Stationary on the free set: check multipliers of the zeroed weights.
            grad = Q @ w - c
            nu = -float(np.mean(grad[idx]))
            mu = grad + nu
            mu[free] = 0.0
            j = int(np.argmin(mu))
            if mu[j] >= -tol * scale:
                break
            free[j] = True
            continue
        shrinking = free & (step < -1e-15)
        alpha = 1.0
        block = -1
        if shrinking.any():
            ratios = np.full(k, np.inf)
            ratios[shrinking] = w[shrinking] / -step[shrinking]
            block = int(np.argmin(ratios))
            alpha = min(1.0, float(ratios[block]))
        w = w + alpha * step
        if alpha < 1.0:
            w[block] = 0.0
            free[block] = False
        w[~free] = 0.0
        w = np.clip(w, 0.0, None)
    else:  # pragma: no cover - defensive; the method is finite
        warnings.warn("style QP did not converge", RuntimeWarning, stacklevel=3)
    w[w < 1e-14] = 0.0
    return w / w.sum()


def solve_style_weights(
    fund, styles, constraint: str = "long_only"
) -> tuple[np.ndarray, float]:
    """Style weights minimising the variance of ``fund - styles @ w``.

    Parameters
    ----------
    fund : array-like, shape (n,)
    styles : array-like, shape (n, k)
    constraint : {"long_only", "sum_to_one", "none"}

    Returns
    -------
    weights : ndarray, shape (k,)
    intercept : float
        Mean per-period selection return ``mean(fund - styles @ w)``.
    """
    if constraint not in _CONSTRAINTS:
        raise ValueError(f"constraint must be one of {_CONSTRAINTS}")
    y = np.asarray(fund, dtype=float)
    X = np.asarray(styles, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("fund must be 1-D and styles 2-D with the same rows")
    yc = y - y.mean()
    Xc = X - X.mean(axis=0)
    Q = Xc.T @ Xc
    c = Xc.T @ yc
    k = X.shape[1]
    ridge = 1e-12 * max(float(np.trace(Q)) / max(k, 1), 1e-300)
    Q = Q + ridge * np.eye(k)
    if constraint == "none":
        w = np.linalg.lstsq(Q, c, rcond=None)[0]
    elif constraint == "sum_to_one":
        w = _kkt_solve(Q, c)
    else:
        w = _long_only_qp(Q, c)
    intercept = float(np.mean(y - X @ w))
    return w, intercept


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _prepare(fund, styles) -> tuple[pd.Series, pd.DataFrame]:
    if isinstance(styles, pd.DataFrame):
        sdf = styles.copy()
    else:
        arr = np.asarray(styles, dtype=float)
        if arr.ndim != 2:
            raise ValueError("styles must be 2-D (one column per style index)")
        index = fund.index if isinstance(fund, pd.Series) else None
        sdf = pd.DataFrame(
            arr, columns=[f"style_{i}" for i in range(arr.shape[1])], index=index
        )
    if sdf.shape[1] < 1:
        raise ValueError("styles needs at least one column")
    if sdf.columns.duplicated().any():
        raise ValueError("style (column) names must be unique")
    if isinstance(fund, pd.Series):
        fs = fund.copy()
    else:
        fs = pd.Series(np.asarray(fund, dtype=float), index=sdf.index)
    if fs.name is None:
        fs.name = "fund"
    if np.ndim(fs.to_numpy()) != 1:
        raise ValueError("fund must be 1-D")
    try:
        fs = fs.astype(float)
        sdf = sdf.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("fund and styles must be numeric") from exc
    joined = sdf.join(fs.rename("__fund__"), how="inner")
    joined = joined.replace([np.inf, -np.inf], np.nan).dropna()
    if ((joined < -1).any()).any():
        raise ValueError(
            "returns below -100% found; pass simple returns (0.01 = +1%), not "
            "percentages or price levels"
        )
    f = joined.pop("__fund__")
    f.name = fs.name
    return f, joined


# Median spacing (days) -> periods per year.
_FREQ_TABLE = (
    (4.0, 252.0),  # daily, with or without weekends
    (10.0, 52.0),
    (20.0, 26.0),
    (45.0, 12.0),
    (135.0, 4.0),
    (270.0, 2.0),
)


def _infer_ppy(index) -> float:
    if not isinstance(index, pd.DatetimeIndex):
        try:
            if pd.api.types.is_numeric_dtype(index):
                raise TypeError("numeric index")
            index = pd.DatetimeIndex(index)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "periods_per_year must be given when the returns index is not "
                "datetime-like"
            ) from exc
    idx = index.dropna().unique().sort_values()
    if len(idx) < 2:
        raise ValueError("need two timestamps to infer periods_per_year")
    spacing = pd.Series(idx).diff().median() / pd.Timedelta(days=1)
    for upper, ppy in _FREQ_TABLE:
        if spacing <= upper:
            return ppy
    return 1.0


def _resolve_ppy(index, periods_per_year) -> float:
    if periods_per_year is None:
        return _infer_ppy(index)
    ppy = float(periods_per_year)
    if not np.isfinite(ppy) or ppy <= 0:
        raise ValueError("periods_per_year must be a positive number")
    return ppy


def _check_size(n: int, k: int, what: str = "observations") -> None:
    if n < k + 2:
        raise ValueError(
            f"need at least {k + 2} aligned {what} for {k} style indexes, got {n}"
        )


def _fit_stats(y: np.ndarray, X: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(R², per-period selection std)."""
    resid = y - X @ w
    var_y = float(np.var(y, ddof=1))
    var_e = float(np.var(resid, ddof=1))
    r2 = 1.0 - var_e / var_y if var_y > 0 else float("nan")
    return r2, math.sqrt(var_e)


# ---------------------------------------------------------------------------
# Single fit
# ---------------------------------------------------------------------------


@dataclass
class StyleResult:
    """Outcome of :func:`style_analysis`.

    Attributes
    ----------
    weights : Series
        Style weights (index = style names).
    r_squared : float
        Style share of variance, ``1 - Var(selection)/Var(fund)``.
    selection_share : float
        ``1 - r_squared``.
    selection_return : float
        Annualised mean selection return (arithmetic, ``mean × ppy``).
    tracking_error : float
        Annualised std of the selection return (vs the style portfolio).
    selection_t : float
        t-statistic of the mean selection return (≈ IR × √years).
    fund, style_portfolio, selection : Series
        Fund returns, fitted style-portfolio returns (no intercept) and their
        difference, on the aligned index.
    weights_ci : DataFrame or None
        Bootstrap ``lower``/``upper`` percentile bounds and ``std`` per style.
    r_squared_ci : (float, float) or None
    bootstrap_weights : DataFrame or None
        One row per bootstrap replicate.
    """

    weights: pd.Series
    r_squared: float
    selection_share: float
    selection_return: float
    tracking_error: float
    selection_t: float
    n_obs: int
    periods_per_year: float
    constraint: str
    fund: pd.Series
    style_portfolio: pd.Series
    selection: pd.Series
    weights_ci: pd.DataFrame | None = None
    r_squared_ci: tuple[float, float] | None = None
    bootstrap_weights: pd.DataFrame | None = field(default=None, repr=False)
    confidence: float | None = None

    @property
    def information_ratio(self) -> float:
        """Annualised selection return / tracking error."""
        if self.tracking_error > 0:
            return self.selection_return / self.tracking_error
        return float("nan")

    def summary(self) -> str:
        lines = [
            f"Style analysis of {self.fund.name} ({self.constraint}, "
            f"{self.n_obs} periods, {self.periods_per_year:g}/yr)",
        ]
        for name, w in self.weights.items():
            line = f"  {str(name):<24s} {w:7.1%}"
            if self.weights_ci is not None:
                lo, hi = self.weights_ci.loc[name, ["lower", "upper"]]
                line += f"   [{lo:6.1%}, {hi:6.1%}]"
            lines.append(line)
        lines.append(
            f"  R² (style share)        {self.r_squared:7.1%}"
            + (
                f"   [{self.r_squared_ci[0]:6.1%}, {self.r_squared_ci[1]:6.1%}]"
                if self.r_squared_ci is not None
                else ""
            )
        )
        lines.append(f"  selection share         {self.selection_share:7.1%}")
        lines.append(
            f"  selection return        {self.selection_return:+7.2%}/yr "
            f"(t = {self.selection_t:+.2f})"
        )
        lines.append(f"  tracking error          {self.tracking_error:7.2%}/yr")
        return "\n".join(lines)

    def to_frame(self) -> pd.DataFrame:
        """Weights (and bootstrap bounds if available) as a DataFrame."""
        out = self.weights.to_frame("weight")
        if self.weights_ci is not None:
            out = out.join(self.weights_ci)
        return out


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap row indices (blocks wrap circularly)."""
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def style_analysis(
    fund,
    styles,
    *,
    constraint: str = "long_only",
    periods_per_year: float | None = None,
    bootstrap: int = 0,
    block_size: int | None = None,
    confidence: float = 0.90,
    seed: int | None = 0,
) -> StyleResult:
    """Fit Sharpe's returns-based style model.

    Parameters
    ----------
    fund : Series or array-like
        Fund returns.
    styles : DataFrame or 2-D array
        Style-index returns, one column per style.
    constraint : {"long_only", "sum_to_one", "none"}
        See the module docstring.
    periods_per_year : float, optional
        Inferred from a DatetimeIndex when omitted.
    bootstrap : int
        Number of moving-block bootstrap replicates for weight / R²
        intervals (0 = none).  Blocks preserve autocorrelation and the
        cross-sectional dependence between fund and styles.
    block_size : int, optional
        Block length; default ``ceil(n ** (1/3))``.
    confidence : float
        Two-sided percentile interval level.
    seed : int, optional
        Seed for the bootstrap.
    """
    if constraint not in _CONSTRAINTS:
        raise ValueError(f"constraint must be one of {_CONSTRAINTS}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if bootstrap < 0:
        raise ValueError("bootstrap must be >= 0")
    f, sdf = _prepare(fund, styles)
    n, k = sdf.shape
    _check_size(n, k)
    ppy = _resolve_ppy(f.index, periods_per_year)
    y = f.to_numpy()
    X = sdf.to_numpy()
    if float(np.var(y)) == 0:
        raise ValueError("fund returns are constant; nothing to explain")
    Xc = X - X.mean(axis=0)
    eig = np.linalg.eigvalsh(Xc.T @ Xc)
    if eig[0] <= 1e-10 * max(eig[-1], 1e-300):
        warnings.warn(
            "style indexes are (nearly) collinear; weights are not uniquely "
            "identified - drop redundant styles",
            UserWarning,
            stacklevel=2,
        )

    w, _ = solve_style_weights(y, X, constraint)
    r2, sd_e = _fit_stats(y, X, w)
    port = X @ w
    sel = y - port
    mean_sel = float(sel.mean())
    t = mean_sel / (sd_e / math.sqrt(n)) if sd_e > 0 else float("nan")

    result = StyleResult(
        weights=pd.Series(w, index=sdf.columns, name="weight"),
        r_squared=r2,
        selection_share=1.0 - r2,
        selection_return=mean_sel * ppy,
        tracking_error=sd_e * math.sqrt(ppy),
        selection_t=t,
        n_obs=n,
        periods_per_year=ppy,
        constraint=constraint,
        fund=f,
        style_portfolio=pd.Series(port, index=f.index, name="style portfolio"),
        selection=pd.Series(sel, index=f.index, name="selection"),
    )

    if bootstrap:
        block = int(block_size) if block_size else max(1, math.ceil(n ** (1 / 3)))
        if block < 1 or block > n:
            raise ValueError("block_size must be between 1 and the sample size")
        rng = np.random.default_rng(seed)
        ws = np.empty((bootstrap, k))
        r2s = np.empty(bootstrap)
        for b in range(bootstrap):
            ii = _block_indices(n, block, rng)
            yb, Xb = y[ii], X[ii]
            if float(np.var(yb)) == 0:
                ws[b], r2s[b] = np.nan, np.nan
                continue
            wb, _ = solve_style_weights(yb, Xb, constraint)
            ws[b] = wb
            r2s[b] = _fit_stats(yb, Xb, wb)[0]
        a = (1.0 - confidence) / 2.0
        boot = pd.DataFrame(ws, columns=sdf.columns)
        result.bootstrap_weights = boot
        result.weights_ci = pd.DataFrame(
            {
                "lower": boot.quantile(a),
                "upper": boot.quantile(1.0 - a),
                "std": boot.std(ddof=1),
            }
        )
        result.r_squared_ci = (
            float(np.nanquantile(r2s, a)),
            float(np.nanquantile(r2s, 1.0 - a)),
        )
        result.confidence = confidence
    return result


# ---------------------------------------------------------------------------
# Rolling fit
# ---------------------------------------------------------------------------


@dataclass
class RollingStyle:
    """Outcome of :func:`rolling_style`.

    Attributes
    ----------
    weights : DataFrame
        Style weights estimated on each window, indexed by the window's last
        date.
    r_squared, tracking_error : Series
        In-window R² and annualised tracking error.
    oos_selection : Series
        Out-of-sample selection return of the period *after* each window:
        the fund's return minus that of the mix estimated on the window
        (indexed by the period it was earned in, so it never uses its own
        return to estimate the mix).
    """

    weights: pd.DataFrame
    r_squared: pd.Series
    tracking_error: pd.Series
    oos_selection: pd.Series
    window: int
    periods_per_year: float
    constraint: str

    @property
    def turnover(self) -> pd.Series:
        """One-way change in weights between consecutive windows (½ Σ|Δw|)."""
        return self.weights.diff().abs().sum(axis=1).iloc[1:] / 2.0

    def oos_summary(self) -> dict:
        """Annualised mean / std / t of the out-of-sample selection return."""
        s = self.oos_selection.dropna()
        n = len(s)
        if n < 2:
            return {
                "n": n,
                "mean": float("nan"),
                "std": float("nan"),
                "t": float("nan"),
            }
        sd = float(s.std(ddof=1))
        return {
            "n": n,
            "mean": float(s.mean()) * self.periods_per_year,
            "std": sd * math.sqrt(self.periods_per_year),
            "t": float(s.mean()) / (sd / math.sqrt(n)) if sd > 0 else float("nan"),
        }


def rolling_style(
    fund,
    styles,
    window: int,
    *,
    step: int = 1,
    constraint: str = "long_only",
    periods_per_year: float | None = None,
) -> RollingStyle:
    """Re-estimate style weights on a rolling window.

    Parameters
    ----------
    window : int
        Observations per window (at least ``k + 2``; Sharpe used 60 months).
    step : int
        Re-estimate every ``step`` observations.  The out-of-sample selection
        return covers every period after the first window, each measured
        against the most recent mix estimated strictly before it.
    """
    if constraint not in _CONSTRAINTS:
        raise ValueError(f"constraint must be one of {_CONSTRAINTS}")
    window = int(window)
    step = int(step)
    if step < 1:
        raise ValueError("step must be >= 1")
    f, sdf = _prepare(fund, styles)
    n, k = sdf.shape
    _check_size(window, k, "observations per window")
    if window > n:
        raise ValueError(f"window ({window}) is longer than the data ({n})")
    ppy = _resolve_ppy(f.index, periods_per_year)
    y = f.to_numpy()
    X = sdf.to_numpy()

    ends = list(range(window, n + 1, step))
    W = np.full((len(ends), k), np.nan)
    r2 = np.full(len(ends), np.nan)
    te = np.full(len(ends), np.nan)
    oos = np.full(n, np.nan)
    for j, end in enumerate(ends):
        yy, XX = y[end - window : end], X[end - window : end]
        if float(np.var(yy)) == 0:
            continue
        w, _ = solve_style_weights(yy, XX, constraint)
        W[j] = w
        r2[j], sd = _fit_stats(yy, XX, w)
        te[j] = sd * math.sqrt(ppy)
        nxt = ends[j + 1] if j + 1 < len(ends) else n
        if end < n:
            seg = slice(end, nxt)
            oos[seg] = y[seg] - X[seg] @ w
    idx = f.index[[e - 1 for e in ends]]
    return RollingStyle(
        weights=pd.DataFrame(W, index=idx, columns=sdf.columns),
        r_squared=pd.Series(r2, index=idx, name="r_squared"),
        tracking_error=pd.Series(te, index=idx, name="tracking_error"),
        oos_selection=pd.Series(oos, index=f.index, name="oos_selection").iloc[window:],
        window=window,
        periods_per_year=ppy,
        constraint=constraint,
    )


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _style_colors(n: int):
    cmap = plt.get_cmap("tab20" if n > 10 else "tab10")
    return [cmap(i % cmap.N) for i in range(n)]


def style_weights_plot(result: StyleResult, ax=None, title: str | None = None):
    """Horizontal bars of the style weights with bootstrap intervals.

    The R², selection share, annualised selection return (with t-stat) and
    tracking error are written in the corner.
    """
    if not isinstance(result, StyleResult):
        raise TypeError("result must be a StyleResult from style_analysis")
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(result.weights) + 2.2))
    else:
        fig = ax.figure
    w = result.weights
    pos = np.arange(len(w))[::-1]
    colors = _style_colors(len(w))
    xerr = None
    if result.weights_ci is not None:
        lo = (w - result.weights_ci["lower"]).clip(lower=0).to_numpy()
        hi = (result.weights_ci["upper"] - w).clip(lower=0).to_numpy()
        xerr = np.vstack([lo, hi])
    ax.barh(
        pos,
        w.to_numpy(),
        color=colors,
        xerr=xerr,
        capsize=3 if xerr is not None else 0,
        ecolor="0.25",
    )
    ax.set_yticks(pos, [str(c) for c in w.index])
    ax.axvline(0, color="0.3", lw=0.8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    label_x = w.clip(lower=0).to_numpy()
    if result.weights_ci is not None:
        label_x = np.maximum(label_x, result.weights_ci["upper"].to_numpy())
    for p, v, lx in zip(pos, w.to_numpy(), label_x):
        ax.annotate(
            f"{v:.1%}",
            (lx, p),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    hi_x = float(
        np.nanmax(
            [w.max()]
            + (
                [result.weights_ci["upper"].max()]
                if result.weights_ci is not None
                else []
            )
        )
    )
    lo_x = float(
        np.nanmin(
            [w.min(), 0.0]
            + (
                [result.weights_ci["lower"].min()]
                if result.weights_ci is not None
                else []
            )
        )
    )
    ax.set_xlim(lo_x - 0.05 if lo_x < 0 else 0, hi_x * 1.25 + 0.02)
    text = (
        f"R² {result.r_squared:.1%}   selection share {result.selection_share:.1%}\n"
        f"selection {result.selection_return:+.2%}/yr (t={result.selection_t:+.2f})   "
        f"TE {result.tracking_error:.2%}/yr"
    )
    if result.confidence is not None:
        text += f"\nbars: {result.confidence:.0%} block-bootstrap intervals"
    ax.text(
        0.98,
        0.02,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round", fc="white", ec="0.8"),
    )
    ax.set_xlabel("style weight")
    ax.set_title(title or f"Returns-based style: {result.fund.name}")
    ax.grid(axis="x", alpha=0.3)
    return fig, ax


def rolling_style_plot(rolling: RollingStyle, title: str | None = None):
    """Stacked-area style drift with the rolling R² in a lower panel.

    Long-only weights stack to 100%.  Negative weights (other constraints)
    cannot be stacked meaningfully, so they are drawn as lines instead.

    Returns
    -------
    fig, (ax_weights, ax_r2)
    """
    if not isinstance(rolling, RollingStyle):
        raise TypeError("rolling must be a RollingStyle from rolling_style")
    W = rolling.weights.dropna(how="all")
    if W.empty:
        raise ValueError("no window could be estimated")
    fig, (ax, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    colors = _style_colors(W.shape[1])
    x = W.index
    if (W.to_numpy() >= -1e-12).all():
        ax.stackplot(
            x,
            W.T.to_numpy(),
            labels=[str(c) for c in W.columns],
            colors=colors,
            alpha=0.85,
        )
        ax.set_ylim(0, max(1.0, float(W.sum(axis=1).max())))
    else:
        for col, colr in zip(W.columns, colors):
            ax.plot(x, W[col], label=str(col), color=colr)
        ax.axhline(0, color="0.3", lw=0.8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("style weight")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    ax.set_title(
        title or f"Rolling style ({rolling.window}-period window, {rolling.constraint})"
    )
    r2 = rolling.r_squared.reindex(x)
    ax2.plot(x, r2, color="0.2")
    ax2.fill_between(x, 0, r2, color="0.6", alpha=0.3)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("R²")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig, (ax, ax2)


def style_fit_plot(result: StyleResult, title: str | None = None):
    """Growth of 1 for the fund and its style portfolio, plus cumulative selection.

    The style portfolio is rebalanced to the fitted weights every period.  The
    lower panel compounds the selection return (fund minus style portfolio).

    Returns
    -------
    fig, (ax_growth, ax_selection)
    """
    if not isinstance(result, StyleResult):
        raise TypeError("result must be a StyleResult from style_analysis")
    fig, (ax, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    x = result.fund.index
    ax.plot(x, (1 + result.fund).cumprod(), label=str(result.fund.name), color="C0")
    ax.plot(
        x,
        (1 + result.style_portfolio).cumprod(),
        label="style portfolio",
        color="C1",
        ls="--",
    )
    ax.set_ylabel("growth of 1")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title(
        title or f"{result.fund.name} vs its style mix (R² {result.r_squared:.0%})"
    )
    cum = (1 + result.selection).cumprod() - 1
    ax2.plot(x, cum, color="C2")
    ax2.fill_between(x, 0, cum, where=cum >= 0, color="C2", alpha=0.25)
    ax2.fill_between(x, 0, cum, where=cum < 0, color="C3", alpha=0.25)
    ax2.axhline(0, color="0.3", lw=0.8)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.set_ylabel("cum. selection")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig, (ax, ax2)
