"""Liquidity risk: spread estimators, liquidation schedules and liquidity-adjusted VaR.

Market VaR assumes a position can be closed at the mid price within the risk
horizon.  This module measures how far that assumption is from reality:

* **Illiquidity and spread estimators** computed from ordinary daily data:

  - :func:`amihud_illiquidity` -- Amihud (2002) price impact per unit of
    dollar volume, ``mean(|r_t| / DV_t)``.
  - :func:`roll_spread` -- Roll (1984) effective spread implied by the
    negative serial covariance of price changes,
    ``S = 2 sqrt(-cov(dp_t, dp_{t-1}))``.
  - :func:`corwin_schultz_spread` -- Corwin & Schultz (2012) high-low spread
    estimator from two-day high/low ranges.

* **Liquidation schedules** (:func:`liquidation_schedule`): days to
  liquidate each position when trading at most a fraction of average daily
  volume, the remaining exposure by day, the share of the portfolio that can
  be turned into cash by day ``t`` and the trading cost of doing so
  (half-spread plus a square-root market-impact term).

* **Liquidity-adjusted VaR** (:func:`liquidity_adjusted_var`): the Bangia,
  Diebold, Schuermann & Stroughair (1999) exogenous spread cost
  ``0.5 * V * (mu_s + k * sigma_s)`` added to market VaR, with market VaR
  optionally scaled to each position's liquidation horizon assuming linear
  liquidation (variance factor ``(n+1)(2n+1) / (6n)`` for ``n`` days).

Plots: :func:`spread_estimates_plot`, :func:`liquidation_profile_plot`,
:func:`lvar_plot` and :func:`liquidity_dashboard`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "amihud_illiquidity",
    "roll_spread",
    "corwin_schultz_spread",
    "spread_statistics",
    "LiquidationSchedule",
    "liquidation_schedule",
    "linear_liquidation_factor",
    "liquidity_adjusted_var",
    "spread_estimates_plot",
    "liquidation_profile_plot",
    "lvar_plot",
    "liquidity_dashboard",
]

_K_CS = 3.0 - 2.0 * math.sqrt(2.0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_frame(data, name: str) -> tuple[pd.DataFrame, bool]:
    """Return ``(frame, was_series)``; numeric, at least two rows."""
    was_series = isinstance(data, pd.Series)
    if was_series:
        frame = data.to_frame(data.name if data.name is not None else name)
    elif isinstance(data, pd.DataFrame):
        frame = data
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            frame = pd.DataFrame({name: arr})
            was_series = True
        elif arr.ndim == 2:
            frame = pd.DataFrame(arr)
        else:
            raise ValueError(f"{name} must be 1-D or 2-D")
    frame = frame.apply(pd.to_numeric, errors="coerce").astype(float)
    if np.isinf(frame.to_numpy()).any():
        raise ValueError(f"{name} contains infinite values")
    if len(frame) < 2:
        raise ValueError(f"{name} needs at least two observations")
    return frame, was_series


def _out(frame_or_series, was_series: bool):
    if was_series and isinstance(frame_or_series, pd.DataFrame):
        return frame_or_series.iloc[:, 0]
    if was_series and isinstance(frame_or_series, pd.Series):
        return float(frame_or_series.iloc[0])
    return frame_or_series


def _check_window(window, n: int) -> int | None:
    if window is None:
        return None
    window = int(window)
    if window < 2:
        raise ValueError("window must be at least 2")
    if window > n:
        raise ValueError("window is longer than the data")
    return window


# ---------------------------------------------------------------------------
# illiquidity / spread estimators
# ---------------------------------------------------------------------------


def amihud_illiquidity(returns, dollar_volume, *, window=None, scale: float = 1e6):
    """Amihud (2002) illiquidity ``mean(|r_t| / DV_t) * scale``.

    Parameters
    ----------
    returns, dollar_volume:
        Aligned Series / DataFrames (or arrays) of simple daily returns and
        traded dollar volume.  Days with zero, negative or missing volume
        are excluded (no trade means no observed price impact).
    window:
        ``None`` for one full-sample value per column, or an integer for a
        rolling mean (at least half the window must be valid days).
    scale:
        Multiplier; the default reports impact per $1 million traded.

    Returns
    -------
    float / Series for a full-sample estimate on one / many assets, or a
    Series / DataFrame of rolling estimates.
    """
    r, was_series = _as_frame(returns, "returns")
    dv, _ = _as_frame(dollar_volume, "dollar_volume")
    if r.shape != dv.shape:
        raise ValueError("returns and dollar_volume must have the same shape")
    dv = dv.set_axis(r.index, axis=0).set_axis(r.columns, axis=1)
    ratio = (r.abs() / dv.where(dv > 0)) * float(scale)
    window = _check_window(window, len(r))
    if window is None:
        out = ratio.mean()
        return _out(out, was_series)
    rolled = ratio.rolling(window, min_periods=max(2, window // 2)).mean()
    return _out(rolled, was_series)


def _roll_from_changes(dp: pd.Series) -> float:
    dp = dp.dropna()
    if len(dp) < 3:
        return np.nan
    a, b = dp.to_numpy()[1:], dp.to_numpy()[:-1]
    cov = float(np.mean((a - a.mean()) * (b - b.mean())))
    return 2.0 * math.sqrt(-cov) if cov < 0 else np.nan


def roll_spread(prices, *, window=None, log: bool = True):
    """Roll (1984) spread ``2 * sqrt(-cov(dp_t, dp_{t-1}))``.

    With ``log=True`` (default) price changes are log returns, so the result
    is a *relative* spread (0.002 = 20 bp).  ``log=False`` uses raw price
    changes and gives the spread in price units.  When the first-order
    autocovariance is non-negative the model does not identify a spread and
    the estimate is ``NaN`` (rather than the common but biased 0).
    """
    p, was_series = _as_frame(prices, "prices")
    if log:
        if (p <= 0).to_numpy().any():
            raise ValueError("prices must be positive when log=True")
        dp = np.log(p).diff()
    else:
        dp = p.diff()
    window = _check_window(window, len(p))
    if window is None:
        out = pd.Series({c: _roll_from_changes(dp[c]) for c in dp.columns})
        return _out(out, was_series)
    rolled = dp.rolling(window, min_periods=max(3, window // 2)).apply(
        lambda x: _roll_from_changes(pd.Series(x)), raw=True
    )
    return _out(rolled, was_series)


def _cs_daily(high: pd.DataFrame, low: pd.DataFrame, clip: bool) -> pd.DataFrame:
    """Two-day Corwin-Schultz spread, indexed by the second day of each pair."""
    hl = np.log(high / low) ** 2
    beta = hl + hl.shift(1)
    h2 = np.maximum(high, high.shift(1))
    l2 = np.minimum(low, low.shift(1))
    gamma = np.log(h2 / l2) ** 2
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K_CS - np.sqrt(gamma / _K_CS)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    if clip:
        spread = spread.clip(lower=0.0)
    return spread


def corwin_schultz_spread(high, low, *, window=None, clip_negative: bool = True):
    """Corwin & Schultz (2012) high-low relative spread estimator.

    For each pair of consecutive days with ``beta`` the sum of the two
    squared log high/low ranges and ``gamma`` the squared log range of the
    two-day high/low,

    ``alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2))``
    and ``S = 2 (e^alpha - 1) / (1 + e^alpha)``.

    Negative two-day estimates are set to zero before averaging (the
    authors' recommended treatment) unless ``clip_negative=False``.  No
    overnight-return adjustment is applied, so gaps between days inflate the
    two-day range; use intraday-consistent highs and lows.

    ``window=None`` averages all two-day estimates; an integer gives a
    rolling mean.  ``window=1`` is not allowed, but the raw two-day series
    can be obtained with ``window=2`` (each value averages two pairs).
    """
    h, was_series = _as_frame(high, "high")
    lo, _ = _as_frame(low, "low")
    if h.shape != lo.shape:
        raise ValueError("high and low must have the same shape")
    lo = lo.set_axis(h.index, axis=0).set_axis(h.columns, axis=1)
    if ((h <= 0) | (lo <= 0)).to_numpy().any():
        raise ValueError("high and low must be positive")
    if (lo > h).to_numpy().any():
        raise ValueError("low exceeds high on some days")
    daily = _cs_daily(h, lo, clip_negative)
    window = _check_window(window, len(h))
    if window is None:
        return _out(daily.mean(), was_series)
    rolled = daily.rolling(window, min_periods=max(2, window // 2)).mean()
    return _out(rolled, was_series)


def spread_statistics(spreads) -> pd.DataFrame:
    """Mean and standard deviation of a relative-spread history per asset.

    Accepts a Series / DataFrame of observed or estimated relative spreads
    (e.g. a rolling :func:`corwin_schultz_spread`) and returns a frame with
    ``spread_mean``, ``spread_std`` and ``n`` columns, ready for
    :func:`liquidity_adjusted_var`.
    """
    s, _ = _as_frame(spreads, "spread")
    if (s < 0).to_numpy().any():
        raise ValueError("spreads must be non-negative")
    return pd.DataFrame(
        {"spread_mean": s.mean(), "spread_std": s.std(ddof=1), "n": s.count()}
    )


# ---------------------------------------------------------------------------
# liquidation schedule
# ---------------------------------------------------------------------------


@dataclass
class LiquidationSchedule:
    """Result of :func:`liquidation_schedule`.

    Attributes
    ----------
    positions:
        Per-position table: ``value``, ``adv`` (dollar ADV), ``daily_capacity``
        (participation * ADV), ``days_to_liquidate`` (fractional),
        ``days`` (whole trading days), ``spread_cost``, ``impact_cost``,
        ``total_cost`` and ``cost_bp`` (cost over gross value, basis points).
    remaining:
        Gross value still held at the end of each day (rows ``0..max days``,
        day 0 = before trading), one column per position.
    liquidated_fraction:
        Share of gross portfolio value converted to cash by the end of each
        day.
    participation:
        The participation rate used.
    """

    positions: pd.DataFrame
    remaining: pd.DataFrame
    liquidated_fraction: pd.Series
    participation: float

    @property
    def horizon(self) -> int:
        """Days needed to liquidate the whole portfolio."""
        return int(self.positions["days"].max())

    def days_to_fraction(self, fraction: float) -> int:
        """First day by which at least ``fraction`` of gross value is cash."""
        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction must lie in (0, 1]")
        hit = self.liquidated_fraction[self.liquidated_fraction >= fraction - 1e-12]
        return int(hit.index[0])


def liquidation_schedule(
    positions,
    adv,
    *,
    participation: float = 0.1,
    spread=None,
    volatility=None,
    impact_coef: float = 1.0,
) -> LiquidationSchedule:
    """Liquidate each position at no more than ``participation`` x ADV per day.

    Parameters
    ----------
    positions:
        Mapping / Series of position market values (dollars; shorts allowed,
        gross value is used).
    adv:
        Average daily dollar volume per position, same index.
    participation:
        Maximum share of ADV traded per day, in ``(0, 1]``.
    spread:
        Optional relative bid-ask spread per position (scalar or Series).
        Each dollar traded pays half the spread.
    volatility:
        Optional daily return volatility per position (scalar or Series) for
        the square-root impact term.  Trading ``q`` dollars on a day costs
        ``impact_coef * sigma * sqrt(q / ADV) * q`` (Almgren-style
        square-root law).
    impact_coef:
        Scale of the square-root impact term (``Y`` in the literature,
        typically ~0.5-1).

    Every day, each position trades ``min(remaining, participation * ADV)``,
    so the last day trades the remainder; positions are independent.
    """
    pos = pd.Series(positions, dtype=float)
    if pos.empty:
        raise ValueError("positions is empty")
    if not np.isfinite(pos.to_numpy()).all():
        raise ValueError("positions must be finite")
    adv_s = pd.Series(adv, dtype=float) if not np.isscalar(adv) else None
    if adv_s is None:
        adv_s = pd.Series(float(adv), index=pos.index)
    missing = pos.index.difference(adv_s.index)
    if len(missing):
        raise ValueError(f"adv missing for positions: {list(missing)}")
    adv_s = adv_s.reindex(pos.index)
    if not (np.isfinite(adv_s.to_numpy()).all() and (adv_s > 0).all()):
        raise ValueError("adv must be positive and finite")
    participation = float(participation)
    if not 0.0 < participation <= 1.0:
        raise ValueError("participation must lie in (0, 1]")
    if impact_coef < 0:
        raise ValueError("impact_coef must be non-negative")

    def _per_position(x, name):
        if x is None:
            return pd.Series(0.0, index=pos.index)
        if np.isscalar(x):
            s = pd.Series(float(x), index=pos.index)
        else:
            s = pd.Series(x, dtype=float)
            if pos.index.difference(s.index).size:
                raise ValueError(f"{name} missing for some positions")
            s = s.reindex(pos.index)
        if not np.isfinite(s.to_numpy()).all() or (s < 0).any():
            raise ValueError(f"{name} must be non-negative and finite")
        return s

    spread_s = _per_position(spread, "spread")
    vol_s = _per_position(volatility, "volatility")

    gross = pos.abs()
    capacity = participation * adv_s
    dtl = gross / capacity
    days = np.ceil(dtl - 1e-12).astype(int).clip(lower=0)
    horizon = int(days.max())

    remaining = pd.DataFrame(
        index=pd.RangeIndex(horizon + 1, name="day"), columns=pos.index, dtype=float
    )
    impact = pd.Series(0.0, index=pos.index)
    left = gross.copy()
    remaining.loc[0] = left
    for t in range(1, horizon + 1):
        q = np.minimum(left, capacity)
        impact += impact_coef * vol_s * np.sqrt(q / adv_s) * q
        left = left - q
        left[left < 1e-9 * gross.clip(lower=1.0)] = 0.0
        remaining.loc[t] = left

    spread_cost = 0.5 * spread_s * gross
    total = spread_cost + impact
    total_gross = float(gross.sum())
    if total_gross > 0:
        liquidated = 1.0 - remaining.sum(axis=1) / total_gross
    else:
        liquidated = pd.Series(1.0, index=remaining.index)
    cost_bp = (total / gross.where(gross > 0)) * 1e4

    table = pd.DataFrame(
        {
            "value": pos,
            "adv": adv_s,
            "daily_capacity": capacity,
            "days_to_liquidate": dtl,
            "days": days,
            "spread_cost": spread_cost,
            "impact_cost": impact,
            "total_cost": total,
            "cost_bp": cost_bp,
        }
    )
    return LiquidationSchedule(
        positions=table,
        remaining=remaining,
        liquidated_fraction=liquidated.rename("liquidated_fraction"),
        participation=participation,
    )


# ---------------------------------------------------------------------------
# liquidity-adjusted VaR
# ---------------------------------------------------------------------------


def linear_liquidation_factor(days) -> np.ndarray | float:
    """Variance multiplier for liquidating linearly over ``n`` days.

    Exposure during day ``t = 1..n`` is ``(n - t + 1) / n`` of the initial
    position, so the variance of the P&L over the liquidation is
    ``sum_t ((n - t + 1) / n)^2 = (n + 1)(2n + 1) / (6n)`` times the one-day
    variance.  Returns the *standard-deviation* factor (its square root);
    ``n = 1`` gives 1.  ``n`` is rounded up to whole days, minimum 1.
    """
    n = np.maximum(np.ceil(np.asarray(days, dtype=float) - 1e-12), 1.0)
    factor = np.sqrt((n + 1.0) * (2.0 * n + 1.0) / (6.0 * n))
    return float(factor) if factor.ndim == 0 else factor


def liquidity_adjusted_var(
    positions,
    volatility,
    spread_mean,
    spread_std=0.0,
    *,
    alpha: float = 0.99,
    k: float | None = None,
    correlation=None,
    liquidation_days=None,
) -> pd.DataFrame:
    """Bangia et al. (1999) liquidity-adjusted VaR per position and portfolio.

    ``LVaR_i = VaR_i + COL_i`` with parametric market VaR
    ``VaR_i = z_alpha * sigma_i * |V_i| * h_i`` and exogenous cost of
    liquidation ``COL_i = 0.5 * |V_i| * (mu_s,i + k * sigma_s,i)``.

    Parameters
    ----------
    positions:
        Mapping / Series of position values.
    volatility:
        Daily return volatility (scalar or per position).
    spread_mean, spread_std:
        Mean and standard deviation of the relative spread (scalar or per
        position), e.g. from :func:`spread_statistics`.
    alpha:
        VaR confidence level.
    k:
        Spread-tail multiplier; defaults to the normal quantile ``z_alpha``.
        Bangia et al. use an empirical value around 2-4.5 because spreads are
        fat tailed.
    correlation:
        Optional correlation matrix (DataFrame indexed by position) for the
        portfolio market VaR; without it positions are aggregated assuming
        perfect correlation (sum of VaRs).  Spread costs always add (worst
        spreads are assumed to coincide).
    liquidation_days:
        Optional days to liquidate per position (e.g. from
        :func:`liquidation_schedule`); market VaR is then scaled by
        :func:`linear_liquidation_factor` (``h_i``).  Default ``h_i = 1``.

    Returns
    -------
    DataFrame indexed by position plus a ``"portfolio"`` row, with columns
    ``value``, ``var``, ``col``, ``lvar``, ``liquidity_share`` (COL / LVaR)
    and ``horizon_factor``.  The portfolio ``var`` uses signed values and the
    correlation matrix, so ``lvar`` there is diversified.
    """
    pos = pd.Series(positions, dtype=float)
    if pos.empty:
        raise ValueError("positions is empty")
    if not np.isfinite(pos.to_numpy()).all():
        raise ValueError("positions must be finite")
    alpha = float(alpha)
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha must lie in (0.5, 1)")
    z = float(stats.norm.ppf(alpha))
    k = z if k is None else float(k)
    if k < 0:
        raise ValueError("k must be non-negative")

    def _vec(x, name):
        if np.isscalar(x):
            s = pd.Series(float(x), index=pos.index)
        else:
            s = pd.Series(x, dtype=float)
            if pos.index.difference(s.index).size:
                raise ValueError(f"{name} missing for some positions")
            s = s.reindex(pos.index)
        if not np.isfinite(s.to_numpy()).all() or (s < 0).any():
            raise ValueError(f"{name} must be non-negative and finite")
        return s

    sigma = _vec(volatility, "volatility")
    mu_s = _vec(spread_mean, "spread_mean")
    sd_s = _vec(spread_std, "spread_std")
    if liquidation_days is None:
        h = pd.Series(1.0, index=pos.index)
    else:
        h = pd.Series(
            linear_liquidation_factor(_vec(liquidation_days, "liquidation_days")),
            index=pos.index,
        )

    gross = pos.abs()
    var = z * sigma * gross * h
    col = 0.5 * gross * (mu_s + k * sd_s)

    scaled = pos * sigma * h
    if correlation is None:
        port_var = float(var.sum())
    else:
        corr = pd.DataFrame(correlation).reindex(index=pos.index, columns=pos.index)
        c = corr.to_numpy(dtype=float)
        if np.isnan(c).any():
            raise ValueError("correlation must cover every position")
        if not np.allclose(c, c.T, atol=1e-10) or not np.allclose(np.diag(c), 1.0):
            raise ValueError("correlation must be symmetric with unit diagonal")
        x = scaled.to_numpy()
        port_var = z * math.sqrt(max(float(x @ c @ x), 0.0))
    port_col = float(col.sum())

    out = pd.DataFrame(
        {"value": pos, "var": var, "col": col, "lvar": var + col, "horizon_factor": h}
    )
    out.loc["portfolio"] = [
        float(pos.sum()),
        port_var,
        port_col,
        port_var + port_col,
        np.nan,
    ]
    out["liquidity_share"] = out["col"] / out["lvar"].where(out["lvar"] > 0)
    return out[["value", "var", "col", "lvar", "liquidity_share", "horizon_factor"]]


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def spread_estimates_plot(
    estimates: dict,
    *,
    ax=None,
    title: str = "Spread / illiquidity estimates",
    bp: bool = True,
):
    """Overlay rolling spread estimators (e.g. Roll and Corwin-Schultz).

    ``estimates`` maps a label to a Series indexed by date.  Values are
    shown in basis points when ``bp=True``.
    """
    if not estimates:
        raise ValueError("estimates is empty")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    mult = 1e4 if bp else 1.0
    for label, series in estimates.items():
        s = pd.Series(series, dtype=float)
        ax.plot(s.index, s.to_numpy() * mult, label=str(label), lw=1.4)
    ax.set_ylabel("spread (bp)" if bp else "spread")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return ax.figure, ax


def liquidation_profile_plot(
    schedule: LiquidationSchedule,
    *,
    ax=None,
    title: str | None = None,
    thresholds=(0.5, 0.9),
):
    """Cumulative share of the portfolio converted to cash by day.

    Each position's remaining value is drawn as a stacked area; the line on
    a twin axis shows the liquidated fraction with markers at
    ``thresholds``.
    """
    if not isinstance(schedule, LiquidationSchedule):
        raise TypeError("schedule must be a LiquidationSchedule")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    rem = schedule.remaining
    order = schedule.positions["days_to_liquidate"].sort_values(ascending=False).index
    rem = rem[order]
    ax.stackplot(
        rem.index, rem.T.to_numpy(), labels=[str(c) for c in rem.columns], alpha=0.8
    )
    ax.set_xlabel("trading day")
    ax.set_ylabel("gross value still held")
    ax2 = ax.twinx()
    frac = schedule.liquidated_fraction
    ax2.plot(
        frac.index,
        frac.to_numpy() * 100,
        color="black",
        lw=2,
        marker="o",
        ms=3,
        label="liquidated",
    )
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("% of portfolio liquidated")
    for th in thresholds:
        d = schedule.days_to_fraction(th)
        ax2.axhline(th * 100, color="grey", ls=":", lw=1)
        ax2.annotate(
            f"{th:.0%} by day {d}",
            (d, th * 100),
            xytext=(5, -12),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_title(title or f"Liquidation profile at {schedule.participation:.0%} of ADV")
    ax.legend(loc="center right", fontsize=7, frameon=False, ncol=2)
    return ax.figure, ax


def lvar_plot(
    lvar: pd.DataFrame,
    *,
    ax=None,
    title: str = "Liquidity-adjusted VaR",
    include_portfolio: bool = False,
):
    """Stacked bars of market VaR and exogenous liquidity cost per position."""
    if not {"var", "col"}.issubset(lvar.columns):
        raise ValueError(
            "lvar must have 'var' and 'col' columns (use liquidity_adjusted_var)"
        )
    data = lvar if include_portfolio else lvar.drop(index="portfolio", errors="ignore")
    data = data.sort_values("lvar", ascending=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(data) + 1)))
    y = np.arange(len(data))
    ax.barh(y, data["var"], color="#4C72B0", label="market VaR")
    ax.barh(y, data["col"], left=data["var"], color="#DD8452", label="liquidity cost")
    for i, share in enumerate(data["liquidity_share"]):
        if np.isfinite(share):
            ax.annotate(
                f"{share:.1%}",
                (data["lvar"].iloc[i], i),
                xytext=(3, -3),
                textcoords="offset points",
                fontsize=8,
            )
    ax.set_yticks(y)
    ax.set_yticklabels([str(i) for i in data.index])
    ax.set_xlabel("loss")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    return ax.figure, ax


def liquidity_dashboard(
    schedule: LiquidationSchedule,
    lvar: pd.DataFrame,
    spreads: dict | None = None,
    *,
    figsize=(14, 9),
):
    """2x2 dashboard: liquidation profile, days to liquidate, LVaR, spreads."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    liquidation_profile_plot(schedule, ax=axes[0, 0])
    dtl = schedule.positions["days_to_liquidate"].sort_values()
    axes[0, 1].barh([str(i) for i in dtl.index], dtl.to_numpy(), color="#55A868")
    axes[0, 1].axvline(1.0, color="grey", ls=":", lw=1)
    axes[0, 1].set_xlabel("days to liquidate")
    axes[0, 1].set_title("Days to liquidate per position")
    lvar_plot(lvar, ax=axes[1, 0])
    if spreads:
        spread_estimates_plot(spreads, ax=axes[1, 1])
    else:
        cost = schedule.positions["cost_bp"].sort_values()
        axes[1, 1].barh([str(i) for i in cost.index], cost.to_numpy(), color="#C44E52")
        axes[1, 1].set_xlabel("liquidation cost (bp of gross value)")
        axes[1, 1].set_title("Liquidation cost")
    fig.tight_layout()
    return fig, axes
