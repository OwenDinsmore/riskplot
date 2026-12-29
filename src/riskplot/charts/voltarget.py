"""Volatility targeting: point-in-time risk scaling and whether it helped.

A volatility-targeted strategy holds ``w_t = target / sigma_hat_t`` units of a
return stream, where ``sigma_hat_t`` is forecast from data available *before*
period ``t``.  Done well it keeps realised risk close to the budget through
calm and turbulent markets and trims exposure ahead of volatility clusters.
Done badly (look-ahead in the forecast, no leverage cap, ignoring turnover) it
looks far better in a backtest than it can be traded.

Forecasts
    :func:`vol_forecast` - point-in-time EWMA or rolling zero-mean volatility.
    The forecast for row ``t`` uses rows ``< t - (lag - 1)`` only, so it never
    sees the return it scales.

Strategy
    :func:`vol_target` - leverage path with a leverage cap/floor, optional
    no-trade band, execution lag and proportional trading costs.  Returns a
    :class:`VolTargetResult` with gross/net returns, leverage, turnover, the
    share of periods the cap binds and the forecast bias statistic.

Evaluation
    :func:`bias_statistic` - standard deviation of ``r_t / sigma_hat_t``
    (1 for an unbiased forecast) with a kurtosis-robust standard error, so a
    forecast that systematically under-predicts risk is flagged.
    :func:`tracking_table` - realised volatility of the scaled and unscaled
    streams per calendar year (or per block), the share of rolling windows
    inside ``target * (1 +/- tolerance)`` and the volatility of volatility.
    :func:`compare_scaling` - Sharpe, volatility, max drawdown, skewness,
    excess kurtosis, worst period and historical CVaR for the scaled (net of
    costs) and unscaled streams; a paired moving-block bootstrap CI and
    p-value for the Sharpe difference; and the Moreira-Muir (2017) spanning
    regression ``scaled_t = alpha + beta * unscaled_t + e_t`` with Newey-West
    standard errors (a positive alpha means scaling added return per unit of
    the original strategy's risk).
    :func:`target_sweep` - the same evaluation over a grid of half-lives (or
    windows), showing the turnover / tracking trade-off.

Plots
    :func:`vol_tracking_plot`, :func:`leverage_plot`, :func:`wealth_plot`,
    :func:`bias_plot`, :func:`sweep_plot`, :func:`voltarget_dashboard`.

References: Moreira and Muir (2017), "Volatility-Managed Portfolios";
Harvey, Hoyle, Korgaonkar, Rattray, Sargaison and Van Hemert (2018), "The
Impact of Volatility Targeting"; RiskMetrics (1996) on EWMA volatility;
Newey and West (1987); Kunsch (1989) on the moving-block bootstrap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "VolTargetResult",
    "vol_forecast",
    "vol_target",
    "bias_statistic",
    "tracking_table",
    "compare_scaling",
    "target_sweep",
    "vol_tracking_plot",
    "leverage_plot",
    "wealth_plot",
    "bias_plot",
    "sweep_plot",
    "voltarget_dashboard",
]


# ----------------------------------------------------------------- helpers
def _as_series(returns) -> pd.Series:
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError("pass a single return series (one column)")
        returns = returns.iloc[:, 0]
    s = (
        pd.Series(returns, dtype=float)
        if not isinstance(returns, pd.Series)
        else returns
    )
    s = s.astype(float)
    if not np.isfinite(s.dropna()).all():
        raise ValueError("returns contain infinite values")
    if s.dropna().size < 10:
        raise ValueError("need at least 10 non-missing returns")
    return s


def _check_positive(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return value


def _ann(ppy: float) -> float:
    return math.sqrt(_check_positive("periods_per_year", ppy))


def _sharpe(r: np.ndarray, ppy: float) -> float:
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan")


def _max_drawdown(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float((wealth / peak - 1.0).min())


def _cvar(r: np.ndarray, alpha: float) -> float:
    """Historical CVaR (positive = loss) with the fractional-tail definition."""
    losses = np.sort(-r[np.isfinite(r)])[::-1]
    n = losses.size
    if n == 0:
        return float("nan")
    k = (1.0 - alpha) * n
    whole = int(math.floor(k))
    total = losses[:whole].sum()
    if whole < n and k > whole:
        total += (k - whole) * losses[whole]
    return float(total / k) if k > 0 else float(losses[0])


def _block_indices(t: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(math.ceil(t / block))
    starts = rng.integers(0, t - block + 1, size=n_blocks)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:t]


def _newey_west_ols(y: np.ndarray, x: np.ndarray, lags: int | None = None):
    """OLS of y on [1, x] with Newey-West (Bartlett) covariance."""
    n = y.size
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    if lags is None:
        lags = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    xe = X * e[:, None]
    s = xe.T @ xe
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = xe[lag:].T @ xe[:-lag]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    return beta, np.sqrt(np.diag(cov)), e, lags


# ---------------------------------------------------------------- forecast
def vol_forecast(
    returns,
    method: str = "ewma",
    halflife: float = 20.0,
    window: int = 60,
    min_periods: int = 20,
    lag: int = 1,
    periods_per_year: float = 252.0,
) -> pd.Series:
    """Point-in-time annualised volatility forecast for each row.

    ``method="ewma"`` uses an exponentially weighted mean of squared returns
    with the given ``halflife``; ``method="rolling"`` the root mean square of
    the last ``window`` returns.  Both are zero-mean (the usual convention for
    daily risk) and are shifted by ``lag`` rows, so the forecast for row ``t``
    uses returns up to row ``t - lag`` only.  Rows without ``min_periods``
    observations of history are NaN.
    """
    r = _as_series(returns)
    if lag < 1:
        raise ValueError("lag must be >= 1 (lag 0 would use the scaled return)")
    sq = r**2
    if method == "ewma":
        _check_positive("halflife", halflife)
        var = sq.ewm(halflife=halflife, min_periods=min_periods, ignore_na=True).mean()
    elif method == "rolling":
        if window < 2:
            raise ValueError("window must be >= 2")
        var = sq.rolling(window, min_periods=min(min_periods, window)).mean()
    else:
        raise ValueError("method must be 'ewma' or 'rolling'")
    vol = np.sqrt(var) * _ann(periods_per_year)
    return vol.shift(lag).rename("forecast_vol")


# ---------------------------------------------------------------- strategy
@dataclass
class VolTargetResult:
    """Output of :func:`vol_target`.

    ``frame`` columns: ``returns`` (unscaled), ``forecast_vol`` (annualised),
    ``leverage`` (position held over the row), ``turnover`` (absolute change
    in leverage traded into the row), ``cost``, ``gross`` (leverage x return)
    and ``net`` (gross minus cost).  Rows before the first forecast are
    dropped.
    """

    frame: pd.DataFrame
    target_vol: float
    max_leverage: float
    min_leverage: float
    periods_per_year: float
    method: str
    params: dict

    @property
    def net(self) -> pd.Series:
        return self.frame["net"]

    @property
    def unscaled(self) -> pd.Series:
        return self.frame["returns"]

    @property
    def leverage(self) -> pd.Series:
        return self.frame["leverage"]

    @property
    def cap_share(self) -> float:
        """Share of periods where the leverage cap binds."""
        lev = self.frame["leverage"].to_numpy()
        return float(np.mean(np.isclose(lev, self.max_leverage)))

    @property
    def annual_turnover(self) -> float:
        return float(self.frame["turnover"].mean() * self.periods_per_year)

    @property
    def cost_drag(self) -> float:
        """Annualised return lost to trading costs."""
        return float(self.frame["cost"].mean() * self.periods_per_year)

    @property
    def realised_vol(self) -> float:
        return float(self.net.std(ddof=1) * math.sqrt(self.periods_per_year))

    def summary(self) -> dict:
        return {
            "target_vol": self.target_vol,
            "realised_vol": self.realised_vol,
            "unscaled_vol": float(
                self.unscaled.std(ddof=1) * math.sqrt(self.periods_per_year)
            ),
            "mean_leverage": float(self.leverage.mean()),
            "cap_share": self.cap_share,
            "annual_turnover": self.annual_turnover,
            "cost_drag": self.cost_drag,
            "n_periods": int(len(self.frame)),
        }


def vol_target(
    returns,
    target_vol: float = 0.10,
    method: str = "ewma",
    halflife: float = 20.0,
    window: int = 60,
    min_periods: int = 20,
    lag: int = 1,
    max_leverage: float = 2.0,
    min_leverage: float = 0.0,
    band: float = 0.0,
    cost_bps: float = 0.0,
    periods_per_year: float = 252.0,
) -> VolTargetResult:
    """Scale ``returns`` to a constant volatility target, point in time.

    Parameters
    ----------
    target_vol : annualised volatility budget (0.10 = 10%).
    method, halflife, window, min_periods, lag : see :func:`vol_forecast`;
        ``lag=2`` models one extra period of execution delay.
    max_leverage, min_leverage : bounds on the position.
    band : relative no-trade band - the position is only changed when the
        desired leverage differs from the current one by more than
        ``band * current`` (0 rebalances every period).
    cost_bps : proportional cost per unit of leverage traded, in basis
        points; charged in the period the trade is held.
    """
    r = _as_series(returns)
    target_vol = _check_positive("target_vol", target_vol)
    _check_positive("max_leverage", max_leverage)
    if min_leverage < 0 or min_leverage > max_leverage:
        raise ValueError("need 0 <= min_leverage <= max_leverage")
    if band < 0:
        raise ValueError("band must be >= 0")
    if cost_bps < 0:
        raise ValueError("cost_bps must be >= 0")
    fc = vol_forecast(r, method, halflife, window, min_periods, lag, periods_per_year)
    ok = fc.notna() & r.notna() & (fc > 0)
    if ok.sum() < 2:
        raise ValueError("not enough history for a forecast; lower min_periods")
    first = ok.to_numpy().argmax()
    r_used = r.iloc[first:]
    fc_used = fc.iloc[first:]
    desired = np.clip(
        target_vol / fc_used.to_numpy(), min_leverage, max_leverage
    )  # NaN where forecast missing
    lev = np.empty(desired.size)
    prev = np.nan
    for i, d in enumerate(desired):
        if not np.isfinite(d):
            cur = prev if np.isfinite(prev) else 0.0
        elif not np.isfinite(prev):
            cur = d
        elif band > 0 and abs(d - prev) <= band * max(prev, 1e-12):
            cur = prev
        else:
            cur = d
        lev[i] = cur
        prev = cur
    turnover = np.abs(np.diff(np.concatenate([[0.0], lev])))
    turnover[0] = abs(lev[0])  # initial build of the position
    cost = turnover * cost_bps / 1e4
    rv = r_used.to_numpy()
    gross = lev * rv
    frame = pd.DataFrame(
        {
            "returns": rv,
            "forecast_vol": fc_used.to_numpy(),
            "leverage": lev,
            "turnover": turnover,
            "cost": cost,
            "gross": gross,
            "net": gross - cost,
        },
        index=r_used.index,
    )
    frame = frame[np.isfinite(frame["returns"])]
    return VolTargetResult(
        frame=frame,
        target_vol=target_vol,
        max_leverage=float(max_leverage),
        min_leverage=float(min_leverage),
        periods_per_year=float(periods_per_year),
        method=method,
        params={
            "halflife": halflife,
            "window": window,
            "min_periods": min_periods,
            "lag": lag,
            "band": band,
            "cost_bps": cost_bps,
        },
    )


# -------------------------------------------------------------- evaluation
def bias_statistic(result: VolTargetResult, level: float = 0.95) -> dict:
    """Forecast bias statistic ``std(r_t / sigma_hat_t)`` with a robust CI.

    A value of 1 means the forecast matches realised risk; above 1 means risk
    was under-forecast (the strategy ran hotter than its budget).  The
    standard error uses the delta method on the sample variance with the
    sample fourth moment, so fat tails widen the interval instead of
    producing false alarms.
    """
    f = result.frame
    per = f["forecast_vol"].to_numpy() / math.sqrt(result.periods_per_year)
    z = f["returns"].to_numpy() / per
    z = z[np.isfinite(z)]
    n = z.size
    if n < 10:
        raise ValueError("need at least 10 forecast periods")
    zc = z - z.mean()
    m2 = np.mean(zc**2)
    m4 = np.mean(zc**4)
    b = math.sqrt(m2 * n / (n - 1))
    se_var = math.sqrt(max(m4 - m2**2, 0.0) / n)
    se = se_var / (2.0 * b) if b > 0 else float("nan")
    zq = stats.norm.ppf(0.5 + level / 2.0)
    t = (b - 1.0) / se if se > 0 else float("nan")
    p = float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else float("nan")
    verdict = "unbiased"
    if p < 1 - level:
        verdict = "under-forecast" if b > 1 else "over-forecast"
    return {
        "bias": b,
        "se": se,
        "ci_low": b - zq * se,
        "ci_high": b + zq * se,
        "p_value": p,
        "n": n,
        "verdict": verdict,
    }


def _periods(index: pd.Index, block: int) -> np.ndarray:
    if isinstance(index, pd.DatetimeIndex):
        return np.asarray(index.year)
    return np.arange(len(index)) // block


def tracking_table(
    result: VolTargetResult,
    roll: int = 63,
    tolerance: float = 0.25,
    block: int = 252,
) -> tuple[pd.DataFrame, dict]:
    """Realised volatility of scaled vs unscaled streams per period.

    Returns ``(table, stats)``.  ``table`` has one row per calendar year (for
    a DatetimeIndex) or per ``block`` rows, with annualised realised vol of
    the net scaled and unscaled streams, mean leverage and the ratio to
    target.  ``stats`` reports, over ``roll``-period rolling windows, the
    share of windows whose scaled vol lies in ``target * (1 +/- tolerance)``
    and the volatility of volatility (coefficient of variation of rolling
    vol) for both streams.
    """
    f = result.frame
    ann = math.sqrt(result.periods_per_year)
    g = _periods(f.index, block)
    rows = []
    for key, sub in f.groupby(g, sort=True):
        if len(sub) < 2:
            continue
        sv = sub["net"].std(ddof=1) * ann
        rows.append(
            {
                "period": key,
                "n": len(sub),
                "scaled_vol": sv,
                "unscaled_vol": sub["returns"].std(ddof=1) * ann,
                "mean_leverage": sub["leverage"].mean(),
                "ratio_to_target": sv / result.target_vol,
            }
        )
    table = pd.DataFrame(rows).set_index("period")
    roll = int(min(roll, max(len(f) // 2, 2)))
    rs = f["net"].rolling(roll).std(ddof=1).dropna() * ann
    ru = f["returns"].rolling(roll).std(ddof=1).dropna() * ann
    lo, hi = result.target_vol * (1 - tolerance), result.target_vol * (1 + tolerance)

    def _cv(x: pd.Series) -> float:
        return (
            float(x.std(ddof=1) / x.mean()) if len(x) > 1 and x.mean() > 0 else np.nan
        )

    out = {
        "roll": roll,
        "share_in_band": float(((rs >= lo) & (rs <= hi)).mean()) if len(rs) else np.nan,
        "unscaled_share_in_band": (
            float(((ru >= lo) & (ru <= hi)).mean()) if len(ru) else np.nan
        ),
        "vol_of_vol_scaled": _cv(rs),
        "vol_of_vol_unscaled": _cv(ru),
        "worst_period_ratio": (
            float(table["ratio_to_target"].max()) if len(table) else np.nan
        ),
    }
    out["vol_stabilised"] = bool(out["vol_of_vol_scaled"] < out["vol_of_vol_unscaled"])
    return table, out


def _stream_stats(r: np.ndarray, ppy: float, alpha: float) -> dict:
    r = r[np.isfinite(r)]
    return {
        "ann_return": float(r.mean() * ppy),
        "ann_vol": float(r.std(ddof=1) * math.sqrt(ppy)),
        "sharpe": _sharpe(r, ppy),
        "max_drawdown": _max_drawdown(r),
        "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)),
        "worst_period": float(r.min()),
        "cvar": _cvar(r, alpha),
    }


def compare_scaling(
    result: VolTargetResult,
    alpha: float = 0.95,
    n_boot: int = 1000,
    block: int | None = None,
    level: float = 0.95,
    seed: int | None = 0,
) -> dict:
    """Did volatility targeting help?  Scaled (net) vs unscaled.

    Returns a dict with:

    ``table`` - one row per stream (``unscaled``, ``scaled``, and
    ``scaled_matched`` = scaled re-levered ex post to the unscaled volatility
    so drawdown/CVaR are compared at equal risk; that row uses the full
    sample and is labelled as such, it is *not* a tradeable strategy).

    ``sharpe_diff`` - scaled minus unscaled Sharpe, with a paired
    moving-block bootstrap CI and two-sided p-value.

    ``spanning`` - Moreira-Muir regression of the scaled net returns on the
    unscaled returns: annualised ``alpha``, ``beta``, Newey-West t-stat of
    alpha, and the appraisal ratio (alpha / residual vol).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    f = result.frame
    ppy = result.periods_per_year
    s = f["net"].to_numpy()
    u = f["returns"].to_numpy()
    n = s.size
    k = u.std(ddof=1) / s.std(ddof=1) if s.std(ddof=1) > 0 else np.nan
    table = pd.DataFrame(
        {
            "unscaled": _stream_stats(u, ppy, alpha),
            "scaled": _stream_stats(s, ppy, alpha),
            "scaled_matched": _stream_stats(s * k, ppy, alpha),
        }
    ).T
    if block is None:
        block = max(1, int(round(n ** (1.0 / 3.0))))
    block = int(min(block, n))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = _block_indices(n, block, rng)
        diffs[b] = _sharpe(s[idx], ppy) - _sharpe(u[idx], ppy)
    diffs = diffs[np.isfinite(diffs)]
    point = _sharpe(s, ppy) - _sharpe(u, ppy)
    a = (1 - level) / 2
    # two-sided p from the bootstrap distribution centred on zero
    centred = diffs - diffs.mean()
    p = float(np.mean(np.abs(centred) >= abs(point))) if diffs.size else np.nan
    sharpe_diff = {
        "diff": point,
        "ci_low": float(np.quantile(diffs, a)) if diffs.size else np.nan,
        "ci_high": float(np.quantile(diffs, 1 - a)) if diffs.size else np.nan,
        "p_value": p,
        "block": block,
        "n_boot": int(diffs.size),
    }
    beta, se, e, lags = _newey_west_ols(s, u)
    resid_vol = float(e.std(ddof=2) * math.sqrt(ppy))
    alpha_ann = float(beta[0] * ppy)
    spanning = {
        "alpha": alpha_ann,
        "beta": float(beta[1]),
        "alpha_t": float(beta[0] / se[0]) if se[0] > 0 else np.nan,
        "alpha_p": (
            float(2 * stats.norm.sf(abs(beta[0] / se[0]))) if se[0] > 0 else np.nan
        ),
        "appraisal_ratio": alpha_ann / resid_vol if resid_vol > 0 else np.nan,
        "nw_lags": lags,
    }
    return {"table": table, "sharpe_diff": sharpe_diff, "spanning": spanning}


def target_sweep(
    returns,
    halflives=(5, 10, 20, 40, 80),
    target_vol: float = 0.10,
    method: str = "ewma",
    **kwargs,
) -> pd.DataFrame:
    """Evaluate :func:`vol_target` over a grid of half-lives (or windows).

    For ``method="rolling"`` the grid values are used as ``window``.  Each
    row reports realised vol, Sharpe (net), turnover, cost drag, cap share,
    the bias statistic and the vol-of-vol.  All runs start on the same row
    (the latest first forecast across the grid) so they are comparable.
    """
    r = _as_series(returns)
    runs = {}
    for h in halflives:
        kw = dict(kwargs)
        if method == "rolling":
            kw["window"] = int(h)
            kw.setdefault("min_periods", int(h))
        else:
            kw["halflife"] = float(h)
        runs[h] = vol_target(r, target_vol=target_vol, method=method, **kw)
    start = max(res.frame.index[0] for res in runs.values())
    rows = []
    for h, res in runs.items():
        res.frame = res.frame.loc[start:]
        bias = bias_statistic(res)
        _, tr = tracking_table(res)
        summ = res.summary()
        rows.append(
            {
                "param": h,
                "realised_vol": summ["realised_vol"],
                "sharpe": _sharpe(res.net.to_numpy(), res.periods_per_year),
                "annual_turnover": summ["annual_turnover"],
                "cost_drag": summ["cost_drag"],
                "cap_share": summ["cap_share"],
                "bias": bias["bias"],
                "vol_of_vol": tr["vol_of_vol_scaled"],
                "share_in_band": tr["share_in_band"],
            }
        )
    return pd.DataFrame(rows).set_index("param")


# ------------------------------------------------------------------- plots
def _ax(ax, figsize=(8, 4.5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def vol_tracking_plot(result: VolTargetResult, roll: int = 63, ax=None):
    """Rolling realised vol of scaled vs unscaled streams against the target."""
    ax = _ax(ax)
    f = result.frame
    ann = math.sqrt(result.periods_per_year)
    roll = int(min(roll, max(len(f) // 2, 2)))
    ax.plot(
        f.index,
        f["returns"].rolling(roll).std() * ann,
        color="#9e9e9e",
        lw=1,
        label="unscaled (realised)",
    )
    ax.plot(
        f.index,
        f["net"].rolling(roll).std() * ann,
        color="#1f77b4",
        lw=1.4,
        label="vol-targeted (realised)",
    )
    ax.plot(
        f.index,
        f["forecast_vol"],
        color="#ff7f0e",
        lw=0.8,
        alpha=0.7,
        label="forecast (unscaled)",
    )
    ax.axhline(result.target_vol, color="k", ls="--", lw=1, label="target")
    ax.set_ylabel(f"annualised vol ({roll}-period rolling)")
    ax.set_title("Volatility tracking")
    ax.legend(fontsize=8, loc="upper left")
    return ax


def leverage_plot(result: VolTargetResult, ax=None):
    """Leverage path with the cap/floor and periods where the cap binds."""
    ax = _ax(ax)
    f = result.frame
    ax.plot(f.index, f["leverage"], color="#2ca02c", lw=1)
    ax.axhline(result.max_leverage, color="#d62728", ls=":", lw=1, label="cap")
    if result.min_leverage > 0:
        ax.axhline(result.min_leverage, color="#d62728", ls=":", lw=1)
    capped = np.isclose(f["leverage"].to_numpy(), result.max_leverage)
    if capped.any():
        ax.scatter(
            f.index[capped],
            f["leverage"].to_numpy()[capped],
            s=4,
            color="#d62728",
            label=f"cap binds ({capped.mean():.0%})",
        )
    ax.set_ylabel("leverage")
    ax.set_title(
        f"Leverage (mean {f['leverage'].mean():.2f}, "
        f"turnover {result.annual_turnover:.1f}x/yr)"
    )
    ax.legend(fontsize=8)
    return ax


def wealth_plot(result: VolTargetResult, matched: bool = True, ax=None):
    """Log wealth of unscaled vs scaled (net) streams.

    With ``matched=True`` the scaled stream is re-levered ex post to the
    unscaled volatility (dashed) for an equal-risk comparison.
    """
    ax = _ax(ax)
    f = result.frame
    u = f["returns"].to_numpy()
    s = f["net"].to_numpy()
    ax.plot(f.index, np.cumsum(np.log1p(u)), color="#9e9e9e", label="unscaled")
    ax.plot(f.index, np.cumsum(np.log1p(s)), color="#1f77b4", label="vol-targeted")
    if matched and s.std() > 0:
        k = u.std() / s.std()
        ax.plot(
            f.index,
            np.cumsum(np.log1p(np.clip(s * k, -0.999, None))),
            color="#1f77b4",
            ls="--",
            lw=1,
            label="vol-targeted, matched risk (ex post)",
        )
    ax.set_ylabel("cumulative log return")
    ax.set_title("Wealth")
    ax.legend(fontsize=8)
    return ax


def bias_plot(result: VolTargetResult, window: int = 126, level: float = 0.95, ax=None):
    """Rolling bias statistic with an approximate normal-theory band."""
    ax = _ax(ax)
    f = result.frame
    per = f["forecast_vol"] / math.sqrt(result.periods_per_year)
    z = f["returns"] / per
    window = int(min(window, max(len(f) // 2, 5)))
    b = z.rolling(window).std()
    zq = stats.norm.ppf(0.5 + level / 2.0)
    half = zq / math.sqrt(2.0 * window)
    ax.plot(f.index, b, color="#9467bd", lw=1.2, label=f"{window}-period bias")
    ax.axhspan(1 - half, 1 + half, color="#9467bd", alpha=0.12, label="normal band")
    ax.axhline(1.0, color="k", lw=0.8)
    full = bias_statistic(result, level)
    ax.set_title(
        f"Forecast bias statistic: {full['bias']:.2f} "
        f"[{full['ci_low']:.2f}, {full['ci_high']:.2f}] ({full['verdict']})"
    )
    ax.set_ylabel("std(r / forecast)")
    ax.legend(fontsize=8)
    return ax


def sweep_plot(sweep: pd.DataFrame, ax=None):
    """Turnover vs tracking (vol-of-vol) across the sweep grid."""
    ax = _ax(ax, (6, 4.5))
    ax.plot(sweep["annual_turnover"], sweep["vol_of_vol"], "o-", color="#1f77b4")
    for p, row in sweep.iterrows():
        ax.annotate(
            str(p),
            (row["annual_turnover"], row["vol_of_vol"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    ax.set_xlabel("annual turnover (x)")
    ax.set_ylabel("vol of vol (CV of rolling vol)")
    ax.set_title("Responsiveness vs trading")
    return ax


def voltarget_dashboard(
    result: VolTargetResult, sweep: pd.DataFrame | None = None, figsize=(14, 9)
):
    """Four or five-panel summary of a volatility-targeting run."""
    n = 5 if sweep is not None else 4
    fig, axes = plt.subplots(3 if n == 5 else 2, 2, figsize=figsize)
    axes = axes.ravel()
    vol_tracking_plot(result, ax=axes[0])
    leverage_plot(result, ax=axes[1])
    wealth_plot(result, ax=axes[2])
    bias_plot(result, ax=axes[3])
    if sweep is not None:
        sweep_plot(sweep, ax=axes[4])
        comp = compare_scaling(result, n_boot=300)
        sd, sp = comp["sharpe_diff"], comp["spanning"]
        axes[5].axis("off")
        axes[5].text(
            0.0,
            0.95,
            "\n".join(
                [
                    f"Sharpe diff  {sd['diff']:+.2f}  "
                    f"[{sd['ci_low']:+.2f}, {sd['ci_high']:+.2f}]  p={sd['p_value']:.2f}",
                    f"Spanning alpha {sp['alpha']:+.2%}/yr  t={sp['alpha_t']:.2f}  "
                    f"beta={sp['beta']:.2f}",
                    f"Cost drag {result.cost_drag:.2%}/yr  "
                    f"cap binds {result.cap_share:.0%}",
                ]
            ),
            va="top",
            family="monospace",
            fontsize=9,
        )
    fig.suptitle(f"Volatility targeting at {result.target_vol:.0%}")
    fig.tight_layout()
    return fig
