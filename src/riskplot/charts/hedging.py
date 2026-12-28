"""Hedge ratios and hedge effectiveness.

How many futures (or swaps, or another asset) should offset a position, how
much risk does that hedge actually remove, and would it pass a hedge
accounting effectiveness test?

Estimation
    :func:`hedge_ratio` - minimum-variance (OLS) hedge ratio
    ``h* = rho * sigma_S / sigma_F`` with OLS or Newey-West (HAC) standard
    errors, a confidence interval, a test of the naive hedge ``h = 1`` and the
    in-sample effectiveness (Ederington R-squared).
    :func:`hedge_ratio_from_moments` - the closed form from correlation and
    volatilities.
    :func:`multi_hedge_ratio` - several hedge instruments at once (e.g. a jet
    fuel exposure hedged with heating oil and crude).
    :func:`rolling_hedge_ratio` - point-in-time rolling, expanding or EWMA
    hedge ratios; the ratio stamped at ``t`` uses data up to ``t`` only and is
    applied to the change over ``t + 1``.

Risk
    :func:`hedged_variance` / :func:`variance_decomposition` - exact split of
    the hedged variance into irreducible basis risk
    ``sigma_S^2 (1 - rho^2)`` and hedge-ratio mismatch
    ``sigma_F^2 (h - h*)^2``.
    :func:`hedge_effectiveness` - variance reduction for any hedge ratio.
    :func:`compare_hedges` - unhedged vs naive vs static (in-sample, look-ahead)
    vs point-in-time rolling hedges, evaluated out of sample.
    :func:`basis_summary` - basis level / change statistics.

Hedge accounting tests (ASC 815 / IAS 39 practice)
    :func:`dollar_offset_test` - period and cumulative dollar-offset ratios
    against the 80-125% corridor, with a materiality floor for the
    small-numbers problem.
    :func:`regression_effectiveness_test` - slope in ``[-1.25, -0.8]``,
    R-squared >= 0.8 and a significant slope.

Sizing
    :func:`optimal_contracts` - ``N* = h* Q_A / Q_F`` or, with tailing,
    ``N* = h* V_A / V_F``.

Plots
    :func:`hedge_scatter_plot`, :func:`variance_curve_plot`,
    :func:`rolling_hedge_ratio_plot`, :func:`dollar_offset_plot`,
    :func:`effectiveness_plot`, :func:`hedging_dashboard`.

References: Ederington (1979); Hull, *Options, Futures and Other
Derivatives*, ch. 3; Newey and West (1987); Finnerty and Grant (2002) on
hedge accounting effectiveness tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "HedgeRatioResult",
    "MultiHedgeResult",
    "RollingHedgeResult",
    "DollarOffsetResult",
    "RegressionTestResult",
    "price_changes",
    "hedge_ratio",
    "hedge_ratio_from_moments",
    "multi_hedge_ratio",
    "rolling_hedge_ratio",
    "hedged_variance",
    "variance_decomposition",
    "hedge_effectiveness",
    "compare_hedges",
    "basis_summary",
    "dollar_offset_test",
    "regression_effectiveness_test",
    "optimal_contracts",
    "hedge_scatter_plot",
    "variance_curve_plot",
    "rolling_hedge_ratio_plot",
    "dollar_offset_plot",
    "effectiveness_plot",
    "hedging_dashboard",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_series(x, name: str) -> pd.Series:
    if isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise ValueError(f"{name} must be one-dimensional")
        x = x.iloc[:, 0]
    if isinstance(x, pd.Series):
        s = x.astype(float)
    else:
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        s = pd.Series(arr)
    if np.isinf(s.to_numpy()).any():
        raise ValueError(f"{name} contains infinite values")
    return s.rename(name)


def _align(y, x, ny: str = "spot", nx: str = "hedge") -> tuple[pd.Series, pd.Series]:
    ys, xs = _as_series(y, ny), _as_series(x, nx)
    if not isinstance(y, pd.Series) or not isinstance(x, pd.Series):
        if len(ys) != len(xs):
            raise ValueError(f"{ny} and {nx} must have the same length")
        xs.index = ys.index
    df = pd.concat([ys, xs], axis=1, join="inner").dropna()
    return df[ny], df[nx]


def _default_lags(n: int) -> int:
    """Newey-West (1994) rule of thumb ``floor(4 (n/100)^(2/9))``."""
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def _ols(y: np.ndarray, X: np.ndarray, hac_lags: int | None):
    """OLS with an intercept column already in ``X``; returns coef, cov, resid."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    if hac_lags is None:
        s2 = float(resid @ resid) / (n - k)
        cov = s2 * XtX_inv
    else:
        u = X * resid[:, None]
        S = u.T @ u
        for lag in range(1, hac_lags + 1):
            w = 1.0 - lag / (hac_lags + 1.0)
            G = u[lag:].T @ u[:-lag]
            S += w * (G + G.T)
        cov = XtX_inv @ S @ XtX_inv * n / (n - k)
    return beta, cov, resid


def price_changes(
    prices, kind: str = "diff", horizon: int = 1, overlapping: bool = False
):
    """Turn price levels into hedge-horizon changes.

    Parameters
    ----------
    prices : Series or DataFrame
        Price levels.
    kind : {"diff", "log", "pct"}
        Dollar changes, log returns or simple returns.
    horizon : int
        Hedge horizon in periods.
    overlapping : bool
        If True return every ``horizon``-period change (overlapping; use HAC
        standard errors with ``hac_lags = horizon - 1``), else only
        non-overlapping ones.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    p = prices.astype(float)
    if kind == "diff":
        ch = p - p.shift(horizon)
    elif kind == "log":
        if (p <= 0).to_numpy().any():
            raise ValueError("log changes need positive prices")
        ch = np.log(p) - np.log(p.shift(horizon))
    elif kind == "pct":
        ch = p / p.shift(horizon) - 1.0
    else:
        raise ValueError("kind must be 'diff', 'log' or 'pct'")
    ch = ch.iloc[horizon:]
    if not overlapping and horizon > 1:
        ch = ch.iloc[::horizon]
    return ch


# ---------------------------------------------------------------------------
# hedge ratio estimation
# ---------------------------------------------------------------------------


@dataclass
class HedgeRatioResult:
    """Minimum-variance hedge ratio estimate."""

    h: float
    se: float
    ci: tuple[float, float]
    intercept: float
    rho: float
    sigma_spot: float
    sigma_hedge: float
    effectiveness: float
    n: int
    alpha: float
    hac_lags: int | None
    t_naive: float
    p_naive: float
    residuals: pd.Series = field(repr=False)

    @property
    def residual_sd(self) -> float:
        """Standard deviation of the hedged position (per unit of exposure)."""
        return float(np.std(self.residuals.to_numpy(), ddof=1))

    def summary(self) -> pd.Series:
        lo, hi = self.ci
        return pd.Series(
            {
                "hedge_ratio": self.h,
                "se": self.se,
                f"ci_low_{1 - self.alpha:.0%}": lo,
                f"ci_high_{1 - self.alpha:.0%}": hi,
                "rho": self.rho,
                "sigma_spot": self.sigma_spot,
                "sigma_hedge": self.sigma_hedge,
                "effectiveness_r2": self.effectiveness,
                "hedged_sd": self.residual_sd,
                "t_vs_naive_h1": self.t_naive,
                "p_vs_naive_h1": self.p_naive,
                "n": self.n,
                "hac_lags": self.hac_lags if self.hac_lags is not None else np.nan,
            }
        )

    def to_markdown(self) -> str:
        lo, hi = self.ci
        se_kind = "OLS" if self.hac_lags is None else f"Newey-West({self.hac_lags})"
        lines = [
            "| quantity | value |",
            "|---|---|",
            f"| hedge ratio h* | {self.h:.4f} |",
            f"| {se_kind} SE | {self.se:.4f} |",
            f"| {1 - self.alpha:.0%} CI | [{lo:.4f}, {hi:.4f}] |",
            f"| correlation | {self.rho:.4f} |",
            f"| effectiveness (R²) | {self.effectiveness:.2%} |",
            f"| naive h=1 test p-value | {self.p_naive:.4f} |",
            f"| observations | {self.n} |",
        ]
        return "\n".join(lines)


def hedge_ratio_from_moments(
    rho: float, sigma_spot: float, sigma_hedge: float
) -> float:
    """Closed-form minimum-variance hedge ratio ``rho * sigma_S / sigma_F``."""
    if sigma_hedge <= 0:
        raise ValueError("sigma_hedge must be positive")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    return float(rho * sigma_spot / sigma_hedge)


def hedge_ratio(
    spot_changes,
    hedge_changes,
    alpha: float = 0.05,
    hac_lags: int | str | None = None,
) -> HedgeRatioResult:
    """Minimum-variance hedge ratio from a regression of spot on hedge changes.

    ``dS_t = a + h dF_t + e_t``; ``h`` equals ``rho sigma_S / sigma_F`` and the
    regression R-squared is the variance reduction of the in-sample optimal
    hedge (Ederington effectiveness).

    Parameters
    ----------
    spot_changes, hedge_changes : array-like or Series
        Changes (or returns) of the exposure and the hedge instrument over the
        hedge horizon. Series are aligned on their index; NaN rows dropped.
    alpha : float
        Confidence-interval level is ``1 - alpha``.
    hac_lags : int, "auto" or None
        None for classical OLS errors; an integer (or "auto" for the
        Newey-West rule of thumb) for HAC errors - needed when changes
        overlap (use ``horizon - 1``) or are autocorrelated.
    """
    y, x = _align(spot_changes, hedge_changes)
    n = len(y)
    if n < 3:
        raise ValueError("need at least 3 paired observations")
    if np.std(x.to_numpy()) == 0:
        raise ValueError("hedge changes have zero variance")
    if hac_lags == "auto":
        hac_lags = _default_lags(n)
    if hac_lags is not None:
        hac_lags = int(hac_lags)
        if hac_lags < 0:
            raise ValueError("hac_lags must be >= 0")
    X = np.column_stack([np.ones(n), x.to_numpy()])
    beta, cov, resid = _ols(y.to_numpy(), X, hac_lags)
    h = float(beta[1])
    se = float(math.sqrt(cov[1, 1]))
    tcrit = stats.t.ppf(1 - alpha / 2, n - 2)
    rho = float(np.corrcoef(y, x)[0, 1])
    t_naive = (h - 1.0) / se if se > 0 else np.inf * np.sign(h - 1.0)
    p_naive = float(2 * stats.t.sf(abs(t_naive), n - 2))
    return HedgeRatioResult(
        h=h,
        se=se,
        ci=(h - tcrit * se, h + tcrit * se),
        intercept=float(beta[0]),
        rho=rho,
        sigma_spot=float(np.std(y, ddof=1)),
        sigma_hedge=float(np.std(x, ddof=1)),
        effectiveness=rho**2,
        n=n,
        alpha=alpha,
        hac_lags=hac_lags,
        t_naive=float(t_naive),
        p_naive=p_naive,
        residuals=pd.Series(resid, index=y.index, name="hedged"),
    )


@dataclass
class MultiHedgeResult:
    """Minimum-variance hedge with several instruments."""

    ratios: pd.Series
    se: pd.Series
    intercept: float
    effectiveness: float
    single_effectiveness: pd.Series
    n: int

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "hedge_ratio": self.ratios,
                "se": self.se,
                "t": self.ratios / self.se,
                "effectiveness_alone": self.single_effectiveness,
            }
        )


def multi_hedge_ratio(
    spot_changes, hedge_changes: pd.DataFrame, hac_lags=None
) -> MultiHedgeResult:
    """Minimum-variance hedge on several instruments (multiple regression).

    The joint ratios minimise ``Var(dS - sum_i h_i dF_i)``; the joint R-squared
    is the variance reduction, compared with each instrument used alone.
    """
    if not isinstance(hedge_changes, pd.DataFrame):
        hedge_changes = pd.DataFrame(np.asarray(hedge_changes, dtype=float))
    y = _as_series(spot_changes, "spot")
    if not isinstance(spot_changes, pd.Series):
        y.index = hedge_changes.index
    df = pd.concat([y, hedge_changes.astype(float)], axis=1, join="inner").dropna()
    yv = df["spot"].to_numpy()
    F = df.drop(columns="spot")
    n, k = F.shape
    if n <= k + 1:
        raise ValueError("need more observations than instruments + 1")
    if hac_lags == "auto":
        hac_lags = _default_lags(n)
    X = np.column_stack([np.ones(n), F.to_numpy()])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("hedge instruments are perfectly collinear")
    beta, cov, resid = _ols(yv, X, hac_lags)
    r2 = 1.0 - float(resid @ resid) / float(((yv - yv.mean()) ** 2).sum())
    single = pd.Series({c: float(np.corrcoef(yv, F[c])[0, 1] ** 2) for c in F.columns})
    return MultiHedgeResult(
        ratios=pd.Series(beta[1:], index=F.columns),
        se=pd.Series(np.sqrt(np.diag(cov))[1:], index=F.columns),
        intercept=float(beta[0]),
        effectiveness=r2,
        single_effectiveness=single,
        n=n,
    )


@dataclass
class RollingHedgeResult:
    """Point-in-time hedge ratios and their out-of-sample performance."""

    ratios: pd.DataFrame  # columns h, se (se NaN for ewma)
    hedged: pd.Series  # out-of-sample hedged changes dS_t - h_{t-1} dF_t
    unhedged: pd.Series  # matching dS_t
    hedge_changes: pd.Series
    method: str
    window: int | None

    @property
    def oos_effectiveness(self) -> float:
        return 1.0 - float(np.var(self.hedged, ddof=1) / np.var(self.unhedged, ddof=1))


def rolling_hedge_ratio(
    spot_changes,
    hedge_changes,
    window: int = 60,
    method: str = "rolling",
    min_periods: int | None = None,
    lam: float = 0.94,
) -> RollingHedgeResult:
    """Point-in-time hedge ratios (no look-ahead).

    The ratio stamped at ``t`` is estimated from observations ``<= t`` and is
    applied to the next change: the out-of-sample hedged change at ``t`` is
    ``dS_t - h_{t-1} dF_t``.

    Parameters
    ----------
    method : {"rolling", "expanding", "ewma"}
        Rolling window OLS, expanding window OLS, or an exponentially weighted
        covariance / variance ratio with decay ``lam`` (RiskMetrics 0.94).
    window : int
        Window for "rolling"; minimum history for the others unless
        ``min_periods`` is given.
    """
    y, x = _align(spot_changes, hedge_changes)
    if method not in {"rolling", "expanding", "ewma"}:
        raise ValueError("method must be 'rolling', 'expanding' or 'ewma'")
    if window < 3:
        raise ValueError("window must be >= 3")
    mp = window if min_periods is None else int(min_periods)
    if mp < 3:
        raise ValueError("min_periods must be >= 3")
    if len(y) <= mp:
        raise ValueError("not enough observations for the window")
    if method == "ewma":
        if not 0 < lam < 1:
            raise ValueError("lam must be in (0, 1)")
        ew = pd.concat([y, x], axis=1).ewm(alpha=1 - lam, min_periods=mp, adjust=True)
        cov = ew.cov()
        cxy = cov.xs("spot", level=1)["hedge"]
        vx = cov.xs("hedge", level=1)["hedge"]
        h = cxy / vx
        se = pd.Series(np.nan, index=h.index)
    else:
        roll = (
            pd.concat([y, x], axis=1).rolling(window, min_periods=mp)
            if method == "rolling"
            else pd.concat([y, x], axis=1).expanding(min_periods=mp)
        )
        cxy = roll.cov().xs("spot", level=1)["hedge"]
        vx = roll.var()["hedge"]
        vy = roll.var()["spot"]
        cnt = roll.count()["hedge"]
        h = cxy / vx
        # OLS slope SE: sqrt((vy - h^2 vx) (n-1) / ((n-2) (n-1) vx))
        resid_var = (vy - h**2 * vx).clip(lower=0) * (cnt - 1) / (cnt - 2)
        se = np.sqrt(resid_var / ((cnt - 1) * vx))
    ratios = pd.DataFrame({"h": h, "se": se})
    h_prev = ratios["h"].shift(1)
    ok = h_prev.notna()
    hedged = (y - h_prev * x)[ok].rename("hedged")
    return RollingHedgeResult(
        ratios=ratios,
        hedged=hedged,
        unhedged=y[ok],
        hedge_changes=x[ok],
        method=method,
        window=window,
    )


# ---------------------------------------------------------------------------
# risk and effectiveness
# ---------------------------------------------------------------------------


def hedged_variance(spot_changes, hedge_changes, h) -> np.ndarray | float:
    """Sample variance of ``dS - h dF`` for one or many hedge ratios."""
    y, x = _align(spot_changes, hedge_changes)
    vy, vx = np.var(y, ddof=1), np.var(x, ddof=1)
    cxy = np.cov(y, x, ddof=1)[0, 1]
    h_arr = np.asarray(h, dtype=float)
    out = vy - 2 * h_arr * cxy + h_arr**2 * vx
    return float(out) if out.ndim == 0 else out


def variance_decomposition(
    spot_changes, hedge_changes, h: float | None = None
) -> pd.Series:
    """Split hedged variance into basis risk and hedge-ratio mismatch.

    ``Var(dS - h dF) = sigma_S^2 (1 - rho^2) + sigma_F^2 (h - h*)^2`` exactly
    (sample moments). The first term is the risk no hedge ratio can remove
    (basis / cross-hedge risk); the second is the cost of using ``h`` instead
    of ``h*``. ``h`` defaults to the naive hedge 1.
    """
    y, x = _align(spot_changes, hedge_changes)
    h = 1.0 if h is None else float(h)
    vy, vx = float(np.var(y, ddof=1)), float(np.var(x, ddof=1))
    rho = float(np.corrcoef(y, x)[0, 1])
    h_star = rho * math.sqrt(vy / vx)
    basis = vy * (1 - rho**2)
    mismatch = vx * (h - h_star) ** 2
    total = basis + mismatch
    return pd.Series(
        {
            "h": h,
            "h_star": h_star,
            "unhedged_variance": vy,
            "basis_risk_variance": basis,
            "mismatch_variance": mismatch,
            "hedged_variance": total,
            "effectiveness": 1 - total / vy,
            "max_effectiveness": rho**2,
            "basis_share": basis / total if total > 0 else np.nan,
        }
    )


def hedge_effectiveness(spot_changes, hedge_changes, h: float) -> float:
    """Variance reduction ``1 - Var(dS - h dF) / Var(dS)`` (Ederington)."""
    y, x = _align(spot_changes, hedge_changes)
    return 1.0 - hedged_variance(y, x, h) / float(np.var(y, ddof=1))


def compare_hedges(
    spot_changes,
    hedge_changes,
    window: int = 60,
    lam: float = 0.94,
) -> pd.DataFrame:
    """Compare hedging rules on the same out-of-sample periods.

    Rows: unhedged, naive (h = 1), static in-sample h* (uses the whole sample,
    so it is look-ahead and flatters itself), and point-in-time rolling,
    expanding and EWMA ratios applied one period ahead. All rules are scored
    on the periods where every point-in-time ratio exists.
    """
    y, x = _align(spot_changes, hedge_changes)
    runs = {
        m: rolling_hedge_ratio(y, x, window=window, method=m, lam=lam)
        for m in ("rolling", "expanding", "ewma")
    }
    idx = runs["rolling"].hedged.index
    for r in runs.values():
        idx = idx.intersection(r.hedged.index)
    if len(idx) < 3:
        raise ValueError("too few out-of-sample periods")
    yo, xo = y.loc[idx], x.loc[idx]
    h_static = hedge_ratio(y, x).h
    series = {
        "unhedged": yo,
        "naive (h=1)": yo - xo,
        "static in-sample h*": yo - h_static * xo,
    }
    for m, r in runs.items():
        series[f"{m} (point-in-time)"] = r.hedged.loc[idx]
    v0 = float(np.var(yo, ddof=1))
    rows = []
    for name, s in series.items():
        v = float(np.var(s, ddof=1))
        rows.append(
            {
                "hedge": name,
                "sd": math.sqrt(v),
                "variance_reduction": 1 - v / v0,
                "mean": float(s.mean()),
                "worst": float(s.min()),
            }
        )
    out = pd.DataFrame(rows).set_index("hedge")
    out.attrs["n_periods"] = len(idx)
    out.attrs["static_h"] = h_static
    return out


def basis_summary(spot_prices, futures_prices) -> pd.Series:
    """Basis ``S - F`` statistics: level, volatility and the volatility of its
    changes relative to spot changes (the risk left by a naive hedge)."""
    s, f = _align(spot_prices, futures_prices, "spot", "futures")
    basis = s - f
    db, ds = basis.diff().dropna(), s.diff().dropna()
    return pd.Series(
        {
            "mean_basis": float(basis.mean()),
            "sd_basis": float(basis.std(ddof=1)),
            "min_basis": float(basis.min()),
            "max_basis": float(basis.max()),
            "last_basis": float(basis.iloc[-1]),
            "sd_basis_change": float(db.std(ddof=1)),
            "sd_spot_change": float(ds.std(ddof=1)),
            "naive_hedge_risk_ratio": float(db.std(ddof=1) / ds.std(ddof=1)),
            "share_contango": float((basis < 0).mean()),
        }
    )


# ---------------------------------------------------------------------------
# hedge accounting effectiveness tests
# ---------------------------------------------------------------------------


@dataclass
class DollarOffsetResult:
    """Dollar-offset effectiveness test results."""

    table: pd.DataFrame
    lower: float
    upper: float
    cumulative_ratio: float
    passed: bool
    immaterial: bool

    def to_markdown(self) -> str:
        verdict = (
            "IMMATERIAL (change below threshold)"
            if self.immaterial
            else ("PASS" if self.passed else "FAIL")
        )
        return (
            f"Cumulative dollar offset {self.cumulative_ratio:.1%} "
            f"(corridor {self.lower:.0%}-{self.upper:.0%}): {verdict}; "
            f"periods in corridor {self.table['period_pass'].mean():.0%}"
        )


def dollar_offset_test(
    item_changes,
    hedge_changes,
    lower: float = 0.80,
    upper: float = 1.25,
    materiality: float = 0.0,
) -> DollarOffsetResult:
    """Dollar-offset test: ``-dHedge / dItem`` inside ``[lower, upper]``.

    Computed per period and cumulatively. ``materiality`` is the absolute
    change in the hedged item below which the ratio is not meaningful (the
    small-numbers problem: a $10 item move offset by $15 is 150% but
    harmless); such periods are flagged ``immaterial`` rather than failed.
    """
    if not 0 < lower < 1 < upper:
        raise ValueError("need 0 < lower < 1 < upper")
    item, hedge = _align(item_changes, hedge_changes, "item", "hedge")
    if len(item) == 0:
        raise ValueError("no paired observations")
    cum_i, cum_h = item.cumsum(), hedge.cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        per = -hedge / item
        cum = -cum_h / cum_i
    per_imm = item.abs() <= materiality
    cum_imm = cum_i.abs() <= materiality
    table = pd.DataFrame(
        {
            "item_change": item,
            "hedge_change": hedge,
            "period_ratio": per.where(~per_imm),
            "period_pass": (per >= lower) & (per <= upper) | per_imm,
            "cumulative_item": cum_i,
            "cumulative_hedge": cum_h,
            "cumulative_ratio": cum.where(~cum_imm),
            "cumulative_pass": (cum >= lower) & (cum <= upper) | cum_imm,
            "immaterial": per_imm,
        }
    )
    last = float(cum.iloc[-1]) if not cum_imm.iloc[-1] else float("nan")
    imm = bool(cum_imm.iloc[-1])
    return DollarOffsetResult(
        table=table,
        lower=lower,
        upper=upper,
        cumulative_ratio=last,
        passed=imm or bool(lower <= last <= upper),
        immaterial=imm,
    )


@dataclass
class RegressionTestResult:
    """Regression-method hedge effectiveness test."""

    slope: float
    slope_se: float
    intercept: float
    r2: float
    f_stat: float
    p_value: float
    n: int
    slope_ok: bool
    r2_ok: bool
    significant: bool
    slope_range: tuple[float, float]
    r2_min: float

    @property
    def passed(self) -> bool:
        return self.slope_ok and self.r2_ok and self.significant

    def summary(self) -> pd.Series:
        return pd.Series(
            {
                "slope": self.slope,
                "slope_se": self.slope_se,
                "r2": self.r2,
                "f_stat": self.f_stat,
                "p_value": self.p_value,
                "n": self.n,
                "slope_ok": self.slope_ok,
                "r2_ok": self.r2_ok,
                "significant": self.significant,
                "passed": self.passed,
            }
        )

    def to_markdown(self) -> str:
        lo, hi = self.slope_range
        mark = {True: "pass", False: "fail"}
        return "\n".join(
            [
                "| criterion | value | threshold | result |",
                "|---|---|---|---|",
                f"| slope | {self.slope:.3f} | [{lo}, {hi}] | {mark[self.slope_ok]} |",
                f"| R² | {self.r2:.3f} | >= {self.r2_min} | {mark[self.r2_ok]} |",
                f"| F-test p | {self.p_value:.4f} | significant | {mark[self.significant]} |",
                f"| **overall** | | | **{'PASS' if self.passed else 'FAIL'}** |",
            ]
        )


def regression_effectiveness_test(
    item_changes,
    hedge_changes,
    slope_range: tuple[float, float] = (-1.25, -0.80),
    r2_min: float = 0.80,
    alpha: float = 0.05,
) -> RegressionTestResult:
    """Regression-method effectiveness test for a designated hedge.

    Regress the hedged item's value change on the hedging derivative's value
    change (``dItem = a + b dHedge``). The common practice thresholds are a
    slope in ``[-1.25, -0.8]``, R-squared of at least 0.8 and a slope that is
    statistically significant (F-test at ``alpha``).
    """
    item, hedge = _align(item_changes, hedge_changes, "item", "hedge")
    n = len(item)
    if n < 3:
        raise ValueError("need at least 3 paired observations")
    if np.std(hedge.to_numpy()) == 0:
        raise ValueError("hedge changes have zero variance")
    res = stats.linregress(hedge.to_numpy(), item.to_numpy())
    r2 = float(res.rvalue**2)
    f = r2 / (1 - r2) * (n - 2) if r2 < 1 else np.inf
    p = float(stats.f.sf(f, 1, n - 2)) if np.isfinite(f) else 0.0
    lo, hi = sorted(slope_range)
    return RegressionTestResult(
        slope=float(res.slope),
        slope_se=float(res.stderr),
        intercept=float(res.intercept),
        r2=r2,
        f_stat=float(f),
        p_value=p,
        n=n,
        slope_ok=bool(lo <= res.slope <= hi),
        r2_ok=bool(r2 >= r2_min),
        significant=bool(p < alpha),
        slope_range=(lo, hi),
        r2_min=r2_min,
    )


# ---------------------------------------------------------------------------
# sizing
# ---------------------------------------------------------------------------


def optimal_contracts(
    h: float,
    exposure_units: float,
    contract_units: float,
    spot_price: float | None = None,
    futures_price: float | None = None,
    tailing: bool = False,
    round_to: str | None = "nearest",
) -> float:
    """Number of futures contracts for a minimum-variance hedge.

    Without tailing ``N* = h* Q_A / Q_F``. With ``tailing=True`` (daily
    settled futures, ``h*`` estimated on returns) ``N* = h* V_A / V_F`` where
    ``V_A = S Q_A`` and ``V_F = F Q_F``. ``round_to`` is "nearest", "floor",
    "ceil" or None for the unrounded number.
    """
    if contract_units <= 0:
        raise ValueError("contract_units must be positive")
    if tailing:
        if spot_price is None or futures_price is None:
            raise ValueError("tailing needs spot_price and futures_price")
        if futures_price <= 0:
            raise ValueError("futures_price must be positive")
        n = h * spot_price * exposure_units / (futures_price * contract_units)
    else:
        n = h * exposure_units / contract_units
    if round_to is None:
        return float(n)
    if round_to == "nearest":
        return float(np.round(n))
    if round_to == "floor":
        return float(math.floor(n))
    if round_to == "ceil":
        return float(math.ceil(n))
    raise ValueError("round_to must be 'nearest', 'floor', 'ceil' or None")


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _ax(ax, figsize=(7, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def hedge_scatter_plot(
    spot_changes, hedge_changes, result: HedgeRatioResult | None = None, ax=None
):
    """Spot vs hedge changes with the fitted minimum-variance line and the
    naive h = 1 line."""
    y, x = _align(spot_changes, hedge_changes)
    result = result or hedge_ratio(y, x)
    fig, ax = _ax(ax)
    ax.scatter(x, y, s=12, alpha=0.5, color="#4C72B0", label="observations")
    grid = np.linspace(float(x.min()), float(x.max()), 50)
    ax.plot(
        grid,
        result.intercept + result.h * grid,
        color="#C44E52",
        lw=2,
        label=f"h* = {result.h:.3f} (R² {result.effectiveness:.0%})",
    )
    lo, hi = result.ci
    ax.fill_between(
        grid,
        result.intercept + lo * grid,
        result.intercept + hi * grid,
        color="#C44E52",
        alpha=0.15,
        label=f"{1 - result.alpha:.0%} CI for h",
    )
    ax.plot(grid, grid, color="grey", ls="--", lw=1, label="naive h = 1")
    ax.set_xlabel("hedge instrument change")
    ax.set_ylabel("exposure change")
    ax.set_title("Minimum-variance hedge ratio")
    ax.legend(fontsize=8)
    return fig, ax


def variance_curve_plot(spot_changes, hedge_changes, h_range=None, ax=None):
    """Hedged standard deviation as a function of the hedge ratio, with the
    irreducible basis-risk floor, h* and the naive hedge marked."""
    y, x = _align(spot_changes, hedge_changes)
    dec = variance_decomposition(y, x, 1.0)
    hs = dec["h_star"]
    if h_range is None:
        h_range = np.linspace(min(0.0, hs - 0.75), max(1.5, hs + 0.75), 200)
    v = hedged_variance(y, x, h_range)
    fig, ax = _ax(ax)
    ax.plot(h_range, np.sqrt(v), color="#4C72B0", lw=2, label="hedged SD")
    ax.axhline(
        math.sqrt(dec["basis_risk_variance"]),
        color="#C44E52",
        ls=":",
        label="basis-risk floor",
    )
    ax.axhline(
        math.sqrt(dec["unhedged_variance"]), color="grey", ls=":", label="unhedged"
    )
    ax.axvline(hs, color="#C44E52", lw=1)
    ax.axvline(1.0, color="grey", ls="--", lw=1)
    ax.annotate(
        f"h* = {hs:.2f}",
        (hs, math.sqrt(dec["basis_risk_variance"])),
        xytext=(4, 10),
        textcoords="offset points",
        fontsize=8,
    )
    ax.set_xlabel("hedge ratio h")
    ax.set_ylabel("SD of hedged position")
    ax.set_title("Risk vs hedge ratio")
    ax.legend(fontsize=8)
    return fig, ax


def rolling_hedge_ratio_plot(
    result: RollingHedgeResult, static_h: float | None = None, z: float = 1.96, ax=None
):
    """Point-in-time hedge ratio path with +/- z SE band."""
    fig, ax = _ax(ax, (9, 4.5))
    r = result.ratios.dropna(subset=["h"])
    ax.plot(r.index, r["h"], color="#4C72B0", lw=1.5, label=f"{result.method} h")
    if r["se"].notna().any():
        ax.fill_between(
            r.index,
            r["h"] - z * r["se"],
            r["h"] + z * r["se"],
            color="#4C72B0",
            alpha=0.2,
            label=f"±{z:g} SE",
        )
    if static_h is not None:
        ax.axhline(
            static_h, color="#C44E52", ls="--", label=f"full-sample h* {static_h:.2f}"
        )
    ax.axhline(1.0, color="grey", ls=":", lw=1)
    ax.set_title(
        f"Point-in-time hedge ratio (OOS effectiveness {result.oos_effectiveness:.0%})"
    )
    ax.set_ylabel("hedge ratio")
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")
    ax.legend(fontsize=8)
    return fig, ax


def dollar_offset_plot(result: DollarOffsetResult, ax=None):
    """Cumulative dollar-offset ratio against the effectiveness corridor."""
    fig, ax = _ax(ax, (9, 4.5))
    t = result.table
    x = np.arange(len(t)) if not isinstance(t.index, pd.DatetimeIndex) else t.index
    ax.axhspan(
        result.lower, result.upper, color="#55A868", alpha=0.15, label="corridor"
    )
    ax.plot(
        x, t["cumulative_ratio"], color="#4C72B0", marker="o", ms=3, label="cumulative"
    )
    fails = ~t["cumulative_pass"]
    if fails.any():
        ax.scatter(
            np.asarray(x)[fails.to_numpy()],
            t["cumulative_ratio"][fails],
            color="#C44E52",
            zorder=3,
            label="outside corridor",
        )
    lo = min(
        0.5,
        (
            float(np.nanmin(t["cumulative_ratio"]))
            if t["cumulative_ratio"].notna().any()
            else 0.5
        ),
    )
    hi = max(
        1.5,
        (
            float(np.nanmax(t["cumulative_ratio"]))
            if t["cumulative_ratio"].notna().any()
            else 1.5
        ),
    )
    ax.set_ylim(lo - 0.05, hi + 0.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Dollar-offset test")
    ax.legend(fontsize=8)
    return fig, ax


def effectiveness_plot(comparison: pd.DataFrame, ax=None):
    """Bar chart of out-of-sample variance reduction by hedging rule."""
    fig, ax = _ax(ax)
    vr = comparison["variance_reduction"]
    colors = ["#C44E52" if "in-sample" in i else "#4C72B0" for i in vr.index]
    ax.barh(vr.index, vr.values, color=colors)
    for i, v in enumerate(vr.values):
        ax.text(v, i, f" {v:.1%}", va="center", fontsize=8)
    ax.set_xlabel("variance reduction vs unhedged")
    ax.set_title("Hedge effectiveness (red = look-ahead)")
    ax.invert_yaxis()
    return fig, ax


def hedging_dashboard(spot_changes, hedge_changes, window: int = 60, figsize=(14, 10)):
    """Scatter + fit, risk vs h, point-in-time ratio and rule comparison."""
    y, x = _align(spot_changes, hedge_changes)
    res = hedge_ratio(y, x)
    roll = rolling_hedge_ratio(y, x, window=window)
    comp = compare_hedges(y, x, window=window)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    hedge_scatter_plot(y, x, res, ax=axes[0, 0])
    variance_curve_plot(y, x, ax=axes[0, 1])
    rolling_hedge_ratio_plot(roll, static_h=res.h, ax=axes[1, 0])
    effectiveness_plot(comp, ax=axes[1, 1])
    fig.tight_layout()
    return fig, axes
