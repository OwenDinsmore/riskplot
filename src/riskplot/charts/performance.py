"""Risk-adjusted performance ratios with honest uncertainty.

A Sharpe ratio of 1.2 from 30 months of data says much less than the same
number from 20 years, and the best of 50 backtested variants will look good
even when every variant is noise.  This module reports the usual ratios
(Sharpe, Sortino, Calmar, Omega, information ratio) together with the
statistics that say how much to trust them:

* the standard error of the Sharpe ratio under non-normal returns
  (Mertens 2002 / Lo 2002, as used by Bailey & Lopez de Prado),
* the **probabilistic Sharpe ratio** (PSR): the probability that the true
  Sharpe ratio exceeds a benchmark, given sample length, skew and kurtosis,
* the **minimum track record length** needed for that probability to reach a
  confidence level,
* the **deflated Sharpe ratio** (DSR): the PSR of the best of ``N`` trials,
  benchmarked against the Sharpe ratio expected from the best of ``N``
  zero-skill strategies.

Plots:

* :func:`sharpe_confidence_plot` - forest plot of annualised Sharpe ratios
  with confidence intervals, PSR labels and an optional deflated hurdle,
* :func:`rolling_ratio_plot` - rolling Sharpe / Sortino / volatility with a
  standard-error band,
* :func:`performance_scorecard_plot` - colour-coded table of the metrics.

Conventions
-----------
``returns`` are simple periodic returns (0.01 = +1%), as a Series (one
strategy) or a DataFrame (one column per strategy).  ``risk_free`` and
``mar`` are *annual* rates converted to per-period rates by compounding;
a Series aligned to the returns index is also accepted for ``risk_free``
(already per-period).  Missing values are dropped per strategy.  Ratios are
annualised with ``periods_per_year`` (inferred from a DatetimeIndex when not
given).  PSR, DSR and track-record length use the per-period (non-annualised)
Sharpe ratio as in the original papers.

References
----------
Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient
Frontier. Journal of Risk 15(2).
Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio.
Journal of Portfolio Management 40(5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

__all__ = [
    "infer_periods_per_year",
    "sharpe_ratio",
    "sharpe_standard_error",
    "probabilistic_sharpe_ratio",
    "min_track_record_length",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "DeflatedSharpe",
    "performance_metrics",
    "rolling_ratios",
    "sharpe_confidence_plot",
    "rolling_ratio_plot",
    "performance_scorecard_plot",
]

_EULER_GAMMA = 0.5772156649015329

# Median spacing (days) -> periods per year.
_FREQ_TABLE = (
    (1.5, 252.0),  # business daily (weekends make the median 1 day)
    (4.0, 252.0),
    (10.0, 52.0),
    (20.0, 26.0),
    (45.0, 12.0),
    (135.0, 4.0),
    (270.0, 2.0),
)


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def infer_periods_per_year(index) -> float:
    """Infer the number of return periods per year from a DatetimeIndex.

    Uses the median spacing between observations: daily data (with or without
    weekends) maps to 252, weekly to 52, bi-weekly to 26, monthly to 12,
    quarterly to 4, semi-annual to 2 and anything longer to 1.

    Raises
    ------
    ValueError
        If the index is not datetime-like or has fewer than two distinct
        timestamps.
    """
    if not isinstance(index, pd.DatetimeIndex):
        try:
            index = pd.DatetimeIndex(index)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "periods_per_year must be given when the returns index is not "
                "datetime-like"
            ) from exc
    idx = index.dropna().unique().sort_values()
    if len(idx) < 2:
        raise ValueError(
            "need at least two timestamps to infer periods_per_year; pass it "
            "explicitly"
        )
    spacing = pd.Series(idx).diff().median() / pd.Timedelta(days=1)
    for upper, ppy in _FREQ_TABLE:
        if spacing <= upper:
            return ppy
    return 1.0


def _as_frame(returns) -> pd.DataFrame:
    if isinstance(returns, pd.DataFrame):
        df = returns.copy()
    elif isinstance(returns, pd.Series):
        df = returns.to_frame(
            name=returns.name if returns.name is not None else "returns"
        )
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim == 1:
            df = pd.DataFrame({"returns": arr})
        elif arr.ndim == 2:
            df = pd.DataFrame(arr, columns=[f"s{i}" for i in range(arr.shape[1])])
        else:
            raise ValueError("returns must be 1-D or 2-D")
    if df.columns.duplicated().any():
        raise ValueError("strategy (column) names must be unique")
    try:
        df = df.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must be numeric") from exc
    df = df.replace([np.inf, -np.inf], np.nan)
    if (df < -1).any().any():
        raise ValueError(
            "returns below -100% found; pass simple returns (0.01 = +1%), not "
            "percentages or log-price levels"
        )
    return df


def _resolve_ppy(df: pd.DataFrame, periods_per_year) -> float:
    if periods_per_year is None:
        return infer_periods_per_year(df.index)
    ppy = float(periods_per_year)
    if not np.isfinite(ppy) or ppy <= 0:
        raise ValueError("periods_per_year must be a positive number")
    return ppy


def _per_period_rate(annual, ppy: float, index) -> pd.Series | float:
    if isinstance(annual, pd.Series):
        return annual.reindex(index).astype(float)
    annual = float(annual)
    if annual <= -1:
        raise ValueError("annual rates must be greater than -100%")
    return (1.0 + annual) ** (1.0 / ppy) - 1.0


def _clean(series: pd.Series) -> np.ndarray:
    return series.dropna().to_numpy(dtype=float)


def _moments(x: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean, sample std, skew, Pearson kurtosis) of ``x``."""
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if x.size > 1 else float("nan")
    if x.size > 2 and np.std(x) > 0:
        skew = float(stats.skew(x, bias=True))
        kurt = float(stats.kurtosis(x, fisher=False, bias=True))
    else:
        skew, kurt = 0.0, 3.0
    return mean, std, skew, kurt


def _sr_variance_term(sr: float, skew: float, kurt: float) -> float:
    """``1 - skew*SR + (kurt-1)/4 * SR^2`` (per-period SR)."""
    return 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr


# ---------------------------------------------------------------------------
# Sharpe statistics
# ---------------------------------------------------------------------------


def sharpe_ratio(returns, risk_free=0.0, periods_per_year=None, annualize=True):
    """Sharpe ratio of excess returns (mean / sample std).

    Returns a float for a Series / 1-D input, otherwise a Series indexed by
    strategy.  Strategies with fewer than two observations or zero volatility
    give NaN.
    """
    df = _as_frame(returns)
    needs_ppy = annualize or not (
        isinstance(risk_free, pd.Series) or float(risk_free) == 0.0
    )
    ppy = _resolve_ppy(df, periods_per_year) if needs_ppy else 1.0
    rf = _per_period_rate(risk_free, ppy, df.index)
    scale = math.sqrt(ppy) if annualize else 1.0
    out = {col: _sr_from(_clean(df[col] - rf)) * scale for col in df.columns}
    return _unwrap(out, returns)


def _sr_from(x: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    std = np.std(x, ddof=1)
    if not std > 0:
        return float("nan")
    return float(np.mean(x) / std)


def _unwrap(out: dict, original):
    if isinstance(original, pd.DataFrame) or (
        not isinstance(original, pd.Series) and np.ndim(original) == 2
    ):
        return pd.Series(out, dtype=float)
    return next(iter(out.values()))


def _psr_from_moments(sr, n, skew, kurt, sr_benchmark) -> float:
    if not np.isfinite(sr) or n < 3:
        return float("nan")
    var_term = _sr_variance_term(sr, skew, kurt)
    if var_term <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(var_term)
    return float(stats.norm.cdf(z))


def sharpe_standard_error(returns, risk_free=0.0, periods_per_year=None):
    """Annualised standard error of the Sharpe ratio, adjusted for skew and
    kurtosis: ``sqrt((1 - g3*SR + (g4-1)/4*SR^2) / (n-1))`` on the
    per-period SR, scaled by ``sqrt(periods_per_year)``."""
    df = _as_frame(returns)
    ppy = _resolve_ppy(df, periods_per_year)
    rf = _per_period_rate(risk_free, ppy, df.index)
    out = {}
    for col in df.columns:
        x = _clean(df[col] - rf)
        sr = _sr_from(x)
        if not np.isfinite(sr) or x.size < 3:
            out[col] = float("nan")
            continue
        _, _, skew, kurt = _moments(x)
        var_term = _sr_variance_term(sr, skew, kurt)
        out[col] = (
            math.sqrt(var_term / (x.size - 1)) * math.sqrt(ppy)
            if var_term > 0
            else float("nan")
        )
    return _unwrap(out, returns)


def probabilistic_sharpe_ratio(
    returns, sr_benchmark=0.0, risk_free=0.0, periods_per_year=None
):
    """Probability that the true Sharpe ratio exceeds ``sr_benchmark``.

    Parameters
    ----------
    sr_benchmark : float
        Benchmark Sharpe ratio, **annualised** (converted to per-period with
        ``periods_per_year``).  0 asks "is there any skill at all?".

    Returns
    -------
    float or Series
        PSR in [0, 1].  NaN for fewer than three observations, zero
        volatility, or when the skew/kurtosis correction is non-positive.
    """
    df = _as_frame(returns)
    ppy = _resolve_ppy(df, periods_per_year)
    rf = _per_period_rate(risk_free, ppy, df.index)
    bench = float(sr_benchmark) / math.sqrt(ppy)
    out = {}
    for col in df.columns:
        x = _clean(df[col] - rf)
        sr = _sr_from(x)
        _, _, skew, kurt = _moments(x) if x.size else (0, 0, 0.0, 3.0)
        out[col] = _psr_from_moments(sr, x.size, skew, kurt, bench)
    return _unwrap(out, returns)


def min_track_record_length(
    returns, sr_benchmark=0.0, confidence=0.95, risk_free=0.0, periods_per_year=None
):
    """Minimum number of periods for PSR(``sr_benchmark``) to reach
    ``confidence``, given the observed Sharpe ratio, skew and kurtosis.

    Returns ``inf`` when the observed Sharpe ratio does not exceed the
    benchmark (no track record length will do).
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    df = _as_frame(returns)
    ppy = _resolve_ppy(df, periods_per_year)
    rf = _per_period_rate(risk_free, ppy, df.index)
    bench = float(sr_benchmark) / math.sqrt(ppy)
    z = stats.norm.ppf(confidence)
    out = {}
    for col in df.columns:
        x = _clean(df[col] - rf)
        sr = _sr_from(x)
        if not np.isfinite(sr) or x.size < 3:
            out[col] = float("nan")
            continue
        if sr <= bench:
            out[col] = float("inf")
            continue
        _, _, skew, kurt = _moments(x)
        var_term = _sr_variance_term(sr, skew, kurt)
        out[col] = (
            1.0 + var_term * (z / (sr - bench)) ** 2 if var_term > 0 else float("nan")
        )
    return _unwrap(out, returns)


def expected_max_sharpe(n_trials: int, sr_variance: float, sr_mean: float = 0.0):
    """Expected maximum of ``n_trials`` Sharpe estimates drawn from a normal
    distribution with the given mean and variance (False Strategy Theorem):

    ``E[max] ~ mean + sqrt(V) * ((1-g) * Z^-1(1-1/N) + g * Z^-1(1-1/(N*e)))``

    where g is the Euler-Mascheroni constant.  Units follow ``sr_variance``
    (per-period in :func:`deflated_sharpe_ratio`).
    """
    n = int(n_trials)
    if n < 1:
        raise ValueError("n_trials must be at least 1")
    if not sr_variance >= 0:
        raise ValueError("sr_variance must be non-negative")
    if n == 1:
        return float(sr_mean)
    q1 = stats.norm.ppf(1.0 - 1.0 / n)
    q2 = stats.norm.ppf(1.0 - 1.0 / (n * math.e))
    return float(
        sr_mean + math.sqrt(sr_variance) * ((1 - _EULER_GAMMA) * q1 + _EULER_GAMMA * q2)
    )


@dataclass
class DeflatedSharpe:
    """Result of :func:`deflated_sharpe_ratio`.

    Attributes
    ----------
    strategy : str
        Column with the highest Sharpe ratio (the one being deflated).
    sharpe : float
        Its annualised Sharpe ratio.
    psr : float
        Its PSR against a zero benchmark (what an unadjusted test reports).
    dsr : float
        Its PSR against the expected best-of-N hurdle.
    hurdle : float
        Annualised Sharpe ratio expected from the best of ``n_trials``
        zero-skill strategies.
    n_trials : int
    sr_std : float
        Annualised cross-trial standard deviation of Sharpe estimates used.
    sharpe_by_trial : pd.Series
        Annualised Sharpe ratio of every column passed in.
    """

    strategy: str
    sharpe: float
    psr: float
    dsr: float
    hurdle: float
    n_trials: int
    sr_std: float
    sharpe_by_trial: pd.Series

    def passed(self, confidence: float = 0.95) -> bool:
        return bool(np.isfinite(self.dsr) and self.dsr >= confidence)

    def summary(self) -> str:
        return (
            f"Best of {self.n_trials} trials: {self.strategy} "
            f"(Sharpe {self.sharpe:.2f}); expected best-of-{self.n_trials} "
            f"under no skill {self.hurdle:.2f}; PSR(0) {self.psr:.1%}, "
            f"deflated {self.dsr:.1%}"
        )


def deflated_sharpe_ratio(
    returns,
    n_trials: int | None = None,
    sr_std: float | None = None,
    risk_free=0.0,
    periods_per_year=None,
) -> DeflatedSharpe:
    """Deflated Sharpe ratio of the best strategy among several trials.

    Parameters
    ----------
    returns : DataFrame
        One column per backtested variant (all the variants you tried, not
        only the survivors).  A Series is accepted together with explicit
        ``n_trials`` and ``sr_std``.
    n_trials : int, optional
        Number of independent trials.  Defaults to the number of columns.
        Pass a smaller *effective* number when the variants are highly
        correlated, or a larger one if more were tried than are passed.
    sr_std : float, optional
        Annualised standard deviation of the Sharpe ratio across trials.
        Defaults to the cross-sectional standard deviation of the columns'
        Sharpe ratios (needs at least two columns).

    Returns
    -------
    DeflatedSharpe
    """
    df = _as_frame(returns)
    ppy = _resolve_ppy(df, periods_per_year)
    rf = _per_period_rate(risk_free, ppy, df.index)
    sr_pp = pd.Series(
        {c: _sr_from(_clean(df[c] - rf)) for c in df.columns}, dtype=float
    )
    finite = sr_pp.dropna()
    if finite.empty:
        raise ValueError("no strategy has a finite Sharpe ratio")
    n = int(n_trials) if n_trials is not None else int(df.shape[1])
    if n < 1:
        raise ValueError("n_trials must be at least 1")
    if sr_std is None:
        if finite.size < 2:
            if n > 1:
                raise ValueError(
                    "sr_std is required when fewer than two strategies are passed"
                )
            var_pp = 0.0
        else:
            var_pp = float(finite.var(ddof=1))
    else:
        if not sr_std >= 0:
            raise ValueError("sr_std must be non-negative")
        var_pp = (float(sr_std) / math.sqrt(ppy)) ** 2
    hurdle_pp = expected_max_sharpe(n, var_pp)
    best = finite.idxmax()
    x = _clean(df[best] - rf)
    _, _, skew, kurt = _moments(x)
    sr = float(finite[best])
    return DeflatedSharpe(
        strategy=str(best),
        sharpe=sr * math.sqrt(ppy),
        psr=_psr_from_moments(sr, x.size, skew, kurt, 0.0),
        dsr=_psr_from_moments(sr, x.size, skew, kurt, hurdle_pp),
        hurdle=hurdle_pp * math.sqrt(ppy),
        n_trials=n,
        sr_std=math.sqrt(var_pp * ppy),
        sharpe_by_trial=sr_pp * math.sqrt(ppy),
    )


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def _max_drawdown(x: np.ndarray) -> float:
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + x)])
    peak = np.maximum.accumulate(wealth)
    return float(np.min(wealth / peak - 1.0))


def performance_metrics(
    returns,
    benchmark=None,
    risk_free=0.0,
    mar=0.0,
    periods_per_year=None,
    confidence=0.95,
) -> pd.DataFrame:
    """Scorecard of return, risk and risk-adjusted ratios per strategy.

    Parameters
    ----------
    returns : Series or DataFrame
        Simple periodic returns, one column per strategy.
    benchmark : Series, optional
        Benchmark returns; adds tracking error, information ratio, beta,
        annualised alpha (CAPM, on excess returns) and correlation, computed
        on the dates both series have.
    risk_free : float or Series
        Annual risk-free rate (or per-period Series) for Sharpe/PSR/alpha.
    mar : float
        Annual minimum acceptable return for Sortino and Omega.
    confidence : float
        Level for the Sharpe confidence interval and min track record.

    Returns
    -------
    DataFrame
        One row per strategy with columns ``n_periods, start, end,
        cagr, total_return, volatility, sharpe, sharpe_se, sharpe_lo,
        sharpe_hi, psr, min_trl_periods, sortino, downside_deviation,
        max_drawdown, calmar, omega, skew, excess_kurtosis, hit_rate,
        best_period, worst_period`` and, with a benchmark, ``tracking_error,
        information_ratio, beta, alpha, correlation``.  Ratios are annualised.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    df = _as_frame(returns)
    ppy = _resolve_ppy(df, periods_per_year)
    rf = _per_period_rate(risk_free, ppy, df.index)
    mar_p = _per_period_rate(mar, ppy, df.index)
    if isinstance(mar_p, pd.Series):
        raise ValueError("mar must be a scalar annual rate")
    z = stats.norm.ppf(0.5 + confidence / 2.0)
    bench = None
    if benchmark is not None:
        bench = _as_frame(benchmark)
        if bench.shape[1] != 1:
            raise ValueError("benchmark must be a single series")
        bench = bench.iloc[:, 0]
        if isinstance(benchmark, pd.Series) is False and len(bench) == len(df):
            bench.index = df.index
    rows = {}
    sqrt_ppy = math.sqrt(ppy)
    for col in df.columns:
        r = df[col].dropna()
        x = r.to_numpy(dtype=float)
        n = x.size
        row: dict = {"n_periods": n}
        row["start"] = r.index[0] if n else None
        row["end"] = r.index[-1] if n else None
        if n < 2:
            rows[col] = row
            continue
        ex = _clean(df[col] - rf)
        mean_ex, std_ex, skew_ex, kurt_ex = _moments(ex)
        sr = _sr_from(ex)
        growth = float(np.prod(1.0 + x))
        row["total_return"] = growth - 1.0
        row["cagr"] = growth ** (ppy / n) - 1.0 if growth > 0 else -1.0
        row["volatility"] = float(np.std(x, ddof=1)) * sqrt_ppy
        row["sharpe"] = sr * sqrt_ppy
        var_term = (
            _sr_variance_term(sr, skew_ex, kurt_ex) if np.isfinite(sr) else np.nan
        )
        se = (
            math.sqrt(var_term / (ex.size - 1)) * sqrt_ppy
            if np.isfinite(var_term) and var_term > 0 and ex.size > 2
            else float("nan")
        )
        row["sharpe_se"] = se
        row["sharpe_lo"] = row["sharpe"] - z * se
        row["sharpe_hi"] = row["sharpe"] + z * se
        row["psr"] = _psr_from_moments(sr, ex.size, skew_ex, kurt_ex, 0.0)
        if not np.isfinite(sr) or ex.size < 3 or not var_term > 0:
            row["min_trl_periods"] = float("nan")
        elif sr <= 0:
            row["min_trl_periods"] = float("inf")
        else:
            zc = stats.norm.ppf(confidence)
            row["min_trl_periods"] = 1.0 + var_term * (zc / sr) ** 2
        below = np.minimum(x - mar_p, 0.0)
        dd_dev = math.sqrt(float(np.mean(below**2)))
        row["downside_deviation"] = dd_dev * sqrt_ppy
        row["sortino"] = (
            float(np.mean(x - mar_p)) / dd_dev * sqrt_ppy
            if dd_dev > 0
            else float("nan")
        )
        mdd = _max_drawdown(x)
        row["max_drawdown"] = mdd
        row["calmar"] = row["cagr"] / abs(mdd) if mdd < 0 else float("nan")
        gains = float(np.sum(np.maximum(x - mar_p, 0.0)))
        losses = float(np.sum(np.maximum(mar_p - x, 0.0)))
        row["omega"] = gains / losses if losses > 0 else float("nan")
        _, _, skew_r, kurt_r = _moments(x)
        row["skew"] = skew_r
        row["excess_kurtosis"] = kurt_r - 3.0
        row["hit_rate"] = float(np.mean(x > 0))
        row["best_period"] = float(np.max(x))
        row["worst_period"] = float(np.min(x))
        if bench is not None:
            joined = pd.concat([r, bench], axis=1, join="inner").dropna()
            if len(joined) >= 3:
                a = joined.iloc[:, 0].to_numpy(float)
                b = joined.iloc[:, 1].to_numpy(float)
                active = a - b
                te = float(np.std(active, ddof=1))
                row["tracking_error"] = te * sqrt_ppy
                row["information_ratio"] = (
                    float(np.mean(active)) / te * sqrt_ppy if te > 0 else float("nan")
                )
                rf_j = (
                    rf.reindex(joined.index).to_numpy(float)
                    if isinstance(rf, pd.Series)
                    else rf
                )
                ae, be = a - rf_j, b - rf_j
                vb = float(np.var(be, ddof=1))
                if vb > 0:
                    beta = float(np.cov(ae, be, ddof=1)[0, 1] / vb)
                    row["beta"] = beta
                    row["alpha"] = float(np.mean(ae) - beta * np.mean(be)) * ppy
                    row["correlation"] = float(np.corrcoef(a, b)[0, 1])
        rows[col] = row
    order = [
        "n_periods", "start", "end", "cagr", "total_return", "volatility",
        "sharpe", "sharpe_se", "sharpe_lo", "sharpe_hi", "psr",
        "min_trl_periods", "sortino", "downside_deviation", "max_drawdown",
        "calmar", "omega", "skew", "excess_kurtosis", "hit_rate",
        "best_period", "worst_period",
    ]  # fmt: skip
    if bench is not None:
        order += ["tracking_error", "information_ratio", "beta", "alpha", "correlation"]
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=order)
    out.index.name = "strategy"
    out.attrs["periods_per_year"] = ppy
    out.attrs["confidence"] = confidence
    return out


# ---------------------------------------------------------------------------
# Rolling ratios
# ---------------------------------------------------------------------------


def rolling_ratios(
    returns,
    window: int,
    risk_free=0.0,
    mar=0.0,
    periods_per_year=None,
    min_periods=None,
) -> pd.DataFrame:
    """Rolling annualised Sharpe, Sortino and volatility for one strategy.

    The Sharpe standard error column uses the normal-returns approximation
    ``sqrt((1 + SR^2/2) / (window-1))`` (per-period SR), annualised; rolling
    higher moments are too noisy to be useful at typical window lengths.

    Returns
    -------
    DataFrame with columns ``sharpe, sharpe_se, sortino, volatility``.
    """
    df = _as_frame(returns)
    if df.shape[1] != 1:
        raise ValueError("rolling_ratios takes a single strategy")
    window = int(window)
    if window < 3:
        raise ValueError("window must be at least 3")
    mp = window if min_periods is None else int(min_periods)
    if not 3 <= mp <= window:
        raise ValueError("min_periods must be between 3 and window")
    ppy = _resolve_ppy(df, periods_per_year)
    r = df.iloc[:, 0]
    rf = _per_period_rate(risk_free, ppy, df.index)
    mar_p = _per_period_rate(mar, ppy, df.index)
    ex = r - rf
    roll = ex.rolling(window, min_periods=mp)
    std = roll.std(ddof=1)
    sr_pp = roll.mean() / std.where(std > 0)
    count = roll.count()
    below = np.minimum(r - mar_p, 0.0).where(r.notna())
    dd = (below**2).rolling(window, min_periods=mp).mean() ** 0.5
    sortino = (r - mar_p).rolling(window, min_periods=mp).mean() / dd.where(dd > 0)
    out = pd.DataFrame(
        {
            "sharpe": sr_pp * math.sqrt(ppy),
            "sharpe_se": np.sqrt((1 + sr_pp**2 / 2) / (count - 1)) * math.sqrt(ppy),
            "sortino": sortino * math.sqrt(ppy),
            "volatility": r.rolling(window, min_periods=mp).std(ddof=1)
            * math.sqrt(ppy),
        },
        index=df.index,
    )
    out.attrs["window"] = window
    out.attrs["periods_per_year"] = ppy
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def sharpe_confidence_plot(
    returns=None,
    metrics: pd.DataFrame | None = None,
    risk_free=0.0,
    periods_per_year=None,
    confidence=0.95,
    deflate: bool = False,
    n_trials: int | None = None,
    sort: bool = True,
    ax=None,
    title: str | None = None,
):
    """Forest plot of annualised Sharpe ratios with confidence intervals.

    Each strategy gets a point and a ``confidence`` interval (non-normal
    standard error) labelled with its PSR.  Intervals crossing zero are drawn
    grey.  With ``deflate=True`` a dashed line marks the Sharpe ratio expected
    from the best of ``n_trials`` (default: number of strategies) zero-skill
    strategies, and the best strategy is annotated with its deflated Sharpe
    ratio.

    Pass either ``returns`` or a precomputed ``metrics`` frame from
    :func:`performance_metrics` (``deflate`` needs ``returns``).
    """
    if metrics is None:
        if returns is None:
            raise ValueError("pass returns or metrics")
        metrics = performance_metrics(
            returns, risk_free=risk_free, periods_per_year=periods_per_year,
            confidence=confidence,
        )  # fmt: skip
    elif deflate and returns is None:
        raise ValueError("deflate=True needs returns")
    m = metrics.dropna(subset=["sharpe"])
    if m.empty:
        raise ValueError("no strategy has a finite Sharpe ratio")
    if sort:
        m = m.sort_values("sharpe")
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, max(2.5, 0.45 * len(m) + 1.2)))
    else:
        fig = ax.figure
    y = np.arange(len(m))
    for i, (name, row) in enumerate(m.iterrows()):
        lo, hi = row["sharpe_lo"], row["sharpe_hi"]
        significant = np.isfinite(lo) and lo > 0
        color = "#2b6cb0" if significant else "#8a8f98"
        if np.isfinite(lo) and np.isfinite(hi):
            ax.hlines(i, lo, hi, color=color, linewidth=2.2)
        ax.plot(row["sharpe"], i, "o", color=color, markersize=7, zorder=3)
        if np.isfinite(row["psr"]):
            x_text = hi if np.isfinite(hi) else row["sharpe"]
            ax.annotate(
                f"PSR {row['psr']:.0%}", (x_text, i), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=8, color="#333",
            )  # fmt: skip
    ax.axvline(0, color="black", linewidth=0.8)
    if deflate:
        res = deflated_sharpe_ratio(
            returns, n_trials=n_trials, risk_free=risk_free,
            periods_per_year=periods_per_year,
        )  # fmt: skip
        ax.axvline(
            res.hurdle, color="#c53030", linestyle="--", linewidth=1.2,
            label=f"expected best of {res.n_trials} with no skill ({res.hurdle:.2f})",
        )  # fmt: skip
        if res.strategy in list(m.index.astype(str)):
            i = list(m.index.astype(str)).index(res.strategy)
            ax.annotate(
                f"deflated {res.dsr:.0%}", (res.sharpe, i), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=8,
                color="#c53030",
            )  # fmt: skip
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_yticks(y)
    ax.set_yticklabels([str(s) for s in m.index])
    ax.set_xlabel(f"Annualised Sharpe ratio ({confidence:.0%} interval)")
    ax.set_ylim(-0.7, len(m) - 0.3)
    ax.set_title(title or "Sharpe ratios with sampling uncertainty")
    ax.grid(axis="x", alpha=0.3)
    return fig, ax


def rolling_ratio_plot(
    returns,
    window: int,
    metric: str = "sharpe",
    risk_free=0.0,
    mar=0.0,
    periods_per_year=None,
    band: float | None = 0.95,
    ax=None,
    title: str | None = None,
):
    """Rolling Sharpe / Sortino / volatility for one or more strategies.

    For ``metric='sharpe'`` and a single strategy, a shaded band shows the
    ``band`` confidence interval from the rolling standard error, which makes
    it obvious how much of the wiggle is just sampling noise.
    """
    if metric not in {"sharpe", "sortino", "volatility"}:
        raise ValueError("metric must be 'sharpe', 'sortino' or 'volatility'")
    df = _as_frame(returns)
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4.5))
    else:
        fig = ax.figure
    ppy = _resolve_ppy(df, periods_per_year)
    for col in df.columns:
        rr = rolling_ratios(
            df[col], window, risk_free=risk_free, mar=mar, periods_per_year=ppy
        )
        (line,) = ax.plot(rr.index, rr[metric], linewidth=1.6, label=str(col))
        if metric == "sharpe" and band and df.shape[1] == 1:
            zb = stats.norm.ppf(0.5 + band / 2.0)
            ax.fill_between(
                rr.index, rr["sharpe"] - zb * rr["sharpe_se"],
                rr["sharpe"] + zb * rr["sharpe_se"], color=line.get_color(),
                alpha=0.18, linewidth=0, label=f"{band:.0%} band",
            )  # fmt: skip
    if metric != "volatility":
        ax.axhline(0, color="black", linewidth=0.8)
    label = {"sharpe": "Sharpe", "sortino": "Sortino", "volatility": "Volatility"}
    ax.set_ylabel(f"Rolling {label[metric]} (annualised)")
    ax.set_title(title or f"Rolling {label[metric]} ({window}-period window)")
    ax.grid(alpha=0.3)
    if df.shape[1] > 1 or (metric == "sharpe" and band):
        ax.legend(fontsize=8, frameon=False)
    return fig, ax


_SCORECARD_DEFAULT = [
    ("cagr", "CAGR", "pct", 1),
    ("volatility", "Vol", "pct", -1),
    ("sharpe", "Sharpe", "num", 1),
    ("psr", "PSR", "pct", 1),
    ("sortino", "Sortino", "num", 1),
    ("calmar", "Calmar", "num", 1),
    ("omega", "Omega", "num", 1),
    ("max_drawdown", "Max DD", "pct", 1),
    ("information_ratio", "IR", "num", 1),
]


def performance_scorecard_plot(
    metrics: pd.DataFrame, columns=None, ax=None, title=None
):
    """Colour-coded table of a :func:`performance_metrics` frame.

    Each column is coloured by its rank across strategies (green = better,
    taking direction into account: lower volatility is better, a shallower
    drawdown is better), so the table reads well even when one column spans
    very different magnitudes.  Missing columns (e.g. ``information_ratio``
    without a benchmark) are skipped.
    """
    spec = [s for s in _SCORECARD_DEFAULT if s[0] in metrics.columns]
    if columns is not None:
        by_key = {s[0]: s for s in _SCORECARD_DEFAULT}
        spec = []
        for c in columns:
            if c not in metrics.columns:
                raise ValueError(f"unknown metric column: {c!r}")
            spec.append(by_key.get(c, (c, c, "num", 1)))
    spec = [s for s in spec if metrics[s[0]].notna().any()]
    if not spec:
        raise ValueError("no metric columns to show")
    n_rows, n_cols = len(metrics), len(spec)
    scores = np.full((n_rows, n_cols), np.nan)
    for j, (key, _, _, sign) in enumerate(spec):
        vals = pd.to_numeric(metrics[key], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if vals.notna().sum() > 1:
            ranks = (sign * vals).rank(pct=True)
            scores[:, j] = (ranks.to_numpy() - ranks.min()) / max(
                ranks.max() - ranks.min(), 1e-12
            )
        elif vals.notna().sum() == 1:
            scores[:, j] = np.where(vals.notna(), 0.5, np.nan)
    if ax is None:
        fig, ax = plt.subplots(
            figsize=(max(6, 1.05 * n_cols + 2), max(2, 0.5 * n_rows + 1.2))
        )
    else:
        fig = ax.figure
    cmap = plt.get_cmap("RdYlGn").with_extremes(bad="#f0f0f0")
    ax.imshow(
        np.ma.masked_invalid(scores), cmap=cmap, aspect="auto",
        norm=TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1), alpha=0.75,
    )  # fmt: skip
    for i in range(n_rows):
        for j, (key, _, kind, _) in enumerate(spec):
            v = metrics.iloc[i][key]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                txt = "-"
            elif isinstance(v, float) and np.isinf(v):
                txt = "inf"
            elif kind == "pct":
                txt = f"{v:.1%}"
            else:
                txt = f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([s[1] for s in spec])
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([str(s) for s in metrics.index])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title or "Performance scorecard", pad=24)
    return fig, ax
