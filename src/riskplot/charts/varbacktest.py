"""Value-at-Risk backtesting.

Does the VaR model breach as often as it promises, are the breaches
independent of each other, and are they unpredictable from information the
model already had?  This module answers those three questions with the
standard regulatory and academic tests, adds finite-sample Monte Carlo
p-values (the asymptotic chi-square approximations are badly sized at the
250-day samples regulators use), and compares competing VaR models with the
quantile (tick) loss.

Conventions
-----------
``returns`` are realised P&L or returns (losses are negative).  ``var`` is
the forecast made *before* each period, quoted as a positive loss amount in
the same units (a 2% one-day 99% VaR is ``0.02``).  Scalars are broadcast;
Series are aligned on the index and rows with any NaN are dropped.
``alpha`` is the tail probability (``0.01`` for a 99% VaR).  A violation
("exception", "hit") is ``returns < -var``.

Tests
-----
- Kupiec (1995) proportion of failures (POF): is the breach rate ``alpha``?
  Likelihood ratio, chi-square(1).
- Christoffersen (1998) independence: does a breach today make one tomorrow
  more likely?  First-order Markov alternative, chi-square(1); and the joint
  conditional-coverage test (POF + independence), chi-square(2).
- Christoffersen & Pelletier (2004) duration test: are the gaps between
  breaches memoryless (exponential) or do they cluster (Weibull shape
  ``b < 1``)?  Censored first and last durations are handled as in the
  original paper.  Chi-square(1).
- Engle & Manganelli (2004) dynamic quantile (DQ) test: regress the demeaned
  hit ``1{breach} - alpha`` on a constant, its own lags and the VaR forecast;
  all coefficients should be zero.  Wald statistic, chi-square(lags + 2).
- Basel (1996) traffic light: green / yellow / red zone from the binomial
  cumulative probability of the exception count (green below 95%, red from
  99.99%), with the Basel plus factor for the 250-day 99% case.

Every likelihood-ratio and Wald test can also report a Monte Carlo p-value
(``n_sim``): hit sequences are simulated as i.i.d. Bernoulli(``alpha``) of the
same length (the exact null), the statistic is recomputed on each and the
p-value is ``(1 + #{sim >= observed}) / (1 + n_sim)``.

Model comparison
----------------
:func:`compare_var_models` backtests several VaR forecasts on the same
returns and ranks them by the mean tick loss
``(alpha - 1{r < -v}) * (r + v)``, the consistent scoring function for a
quantile, with a Diebold-Mariano test (Newey-West variance) of each model's
loss differential against a benchmark.

Plots
-----
:func:`var_exceedance_plot`, :func:`traffic_light_plot`,
:func:`duration_plot`, :func:`backtest_pvalue_plot`,
:func:`model_comparison_plot` and the 2x2 :func:`var_backtest_dashboard`.
All return ``(fig, ax)`` (``(fig, axes)`` for the dashboard).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import xlogy

__all__ = [
    "BASEL_PLUS_FACTORS",
    "VaRBacktest",
    "align_inputs",
    "backtest_pvalue_plot",
    "basel_traffic_light",
    "christoffersen_independence",
    "compare_var_models",
    "conditional_coverage",
    "duration_plot",
    "duration_test",
    "dynamic_quantile_test",
    "hit_durations",
    "kupiec_pof",
    "model_comparison_plot",
    "rolling_var_backtest",
    "tick_loss",
    "traffic_light_plot",
    "var_backtest",
    "var_backtest_dashboard",
    "var_exceedance_plot",
]

#: Basel Committee (1996) plus factor by exception count, 250 days at 99%.
BASEL_PLUS_FACTORS = {
    0: 0.0,
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.40,
    6: 0.50,
    7: 0.65,
    8: 0.75,
    9: 0.85,
}

_ZONE_COLORS = {"green": "#2e7d32", "yellow": "#f9a825", "red": "#c62828"}


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return alpha


def align_inputs(returns, var) -> pd.DataFrame:
    """Align ``returns`` and ``var`` into a two-column frame, dropping NaNs.

    Either argument may be a scalar (broadcast), an array (positional) or a
    Series (aligned on the index).  Raises if ``var`` has negative values or
    nothing is left after alignment.
    """
    if np.isscalar(returns):
        raise TypeError("returns must be array-like, not a scalar")
    if isinstance(returns, pd.Series):
        r = returns.astype(float)
    else:
        r = pd.Series(np.asarray(returns, dtype=float).ravel())
    if np.isscalar(var):
        v = pd.Series(float(var), index=r.index)
    elif isinstance(var, pd.Series):
        v = var.astype(float)
        if not isinstance(returns, pd.Series):
            if len(v) != len(r):
                raise ValueError("var and returns have different lengths")
            v = pd.Series(v.to_numpy(), index=r.index)
    else:
        arr = np.asarray(var, dtype=float).ravel()
        if len(arr) != len(r):
            raise ValueError("var and returns have different lengths")
        v = pd.Series(arr, index=r.index)
    frame = pd.concat({"returns": r, "var": v}, axis=1, join="inner").dropna()
    if frame.empty:
        raise ValueError("no overlapping non-NaN observations")
    if (frame["var"] < 0).any():
        raise ValueError(
            "var must be quoted as a positive loss (found negative values)"
        )
    return frame


def _hits_array(hits) -> np.ndarray:
    h = np.asarray(hits)
    if h.ndim != 1:
        raise ValueError("hits must be one-dimensional")
    if h.dtype != bool:
        if not np.isin(h, (0, 1)).all():
            raise ValueError("hits must be boolean or 0/1")
        h = h.astype(bool)
    return h


# ---------------------------------------------------------------------------
# Individual tests
# ---------------------------------------------------------------------------


def _pof_stat(n: np.ndarray | int, x: np.ndarray | int, alpha: float):
    n = np.asarray(n, dtype=float)
    x = np.asarray(x, dtype=float)
    pihat = np.divide(x, n, out=np.zeros_like(x), where=n > 0)
    ll_null = xlogy(n - x, 1 - alpha) + xlogy(x, alpha)
    ll_alt = xlogy(n - x, 1 - pihat) + xlogy(x, pihat)
    return np.maximum(2.0 * (ll_alt - ll_null), 0.0)


def kupiec_pof(n: int, x: int, alpha: float) -> dict:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test.

    Parameters
    ----------
    n : int
        Number of observations.
    x : int
        Number of VaR exceptions.
    alpha : float
        Promised exception probability.

    Returns
    -------
    dict
        ``stat``, ``pvalue`` (chi-square(1)), ``rate`` (``x / n``),
        ``expected`` (``n * alpha``) and ``direction`` (``"too many"`` /
        ``"too few"`` / ``"as expected"``).
    """
    alpha = _check_alpha(alpha)
    n, x = int(n), int(x)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("need n > 0 and 0 <= x <= n")
    stat = float(_pof_stat(n, x, alpha))
    expected = n * alpha
    direction = (
        "too many" if x > expected else ("too few" if x < expected else "as expected")
    )
    return {
        "stat": stat,
        "pvalue": float(stats.chi2.sf(stat, 1)),
        "rate": x / n,
        "expected": expected,
        "direction": direction,
    }


def _transition_counts(h: np.ndarray) -> np.ndarray:
    """Return ``[n00, n01, n10, n11]`` for each row of a 2-D hit matrix."""
    prev, cur = h[..., :-1], h[..., 1:]
    n00 = np.sum(~prev & ~cur, axis=-1)
    n01 = np.sum(~prev & cur, axis=-1)
    n10 = np.sum(prev & ~cur, axis=-1)
    n11 = np.sum(prev & cur, axis=-1)
    return np.stack([n00, n01, n10, n11], axis=-1).astype(float)


def _ind_stat(counts: np.ndarray) -> np.ndarray:
    n00, n01, n10, n11 = np.moveaxis(counts, -1, 0)
    a0 = n00 + n01
    a1 = n10 + n11
    pi0 = np.divide(n01, a0, out=np.zeros_like(n01), where=a0 > 0)
    pi1 = np.divide(n11, a1, out=np.zeros_like(n11), where=a1 > 0)
    pi = np.divide(n01 + n11, a0 + a1, out=np.zeros_like(n01), where=(a0 + a1) > 0)
    ll_alt = (
        xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    )
    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    return np.maximum(2.0 * (ll_alt - ll_null), 0.0)


def christoffersen_independence(hits) -> dict:
    """Christoffersen (1998) Markov independence test.

    Compares a first-order Markov chain for the hit sequence (breach
    probability depends on whether yesterday breached) with an i.i.d.
    Bernoulli chain.  Positive clustering shows up as ``pi_11 > pi_01``.

    Returns
    -------
    dict
        ``stat``, ``pvalue`` (chi-square(1)), transition counts ``n00``,
        ``n01``, ``n10``, ``n11`` and the conditional breach probabilities
        ``pi_01`` (after a quiet day) and ``pi_11`` (after a breach; NaN if
        there was no breach before the last day).
    """
    h = _hits_array(hits)
    if len(h) < 2:
        raise ValueError("need at least two observations")
    counts = _transition_counts(h)
    n00, n01, n10, n11 = counts
    stat = float(_ind_stat(counts))
    return {
        "stat": stat,
        "pvalue": float(stats.chi2.sf(stat, 1)),
        "n00": int(n00),
        "n01": int(n01),
        "n10": int(n10),
        "n11": int(n11),
        "pi_01": n01 / (n00 + n01) if n00 + n01 > 0 else np.nan,
        "pi_11": n11 / (n10 + n11) if n10 + n11 > 0 else np.nan,
    }


def conditional_coverage(hits, alpha: float) -> dict:
    """Christoffersen (1998) conditional coverage: POF + independence, chi-square(2).

    The POF part is computed on observations ``2..n`` so that the two
    likelihood ratios add up exactly, as in the original paper.
    """
    alpha = _check_alpha(alpha)
    h = _hits_array(hits)
    if len(h) < 2:
        raise ValueError("need at least two observations")
    stat = float(_cc_stat(h[None, :], alpha)[0])
    return {"stat": stat, "pvalue": float(stats.chi2.sf(stat, 2))}


def _cc_stat(h2d: np.ndarray, alpha: float) -> np.ndarray:
    counts = _transition_counts(h2d)
    n = counts.sum(axis=-1)
    x = counts[..., 1] + counts[..., 3]
    return _pof_stat(n, x, alpha) + _ind_stat(counts)


def hit_durations(hits) -> tuple[np.ndarray, np.ndarray]:
    """Durations between breaches with censoring flags.

    Following Christoffersen & Pelletier (2004): durations are the gaps
    between consecutive hit times.  If the sample does not start with a hit,
    the time to the first hit is prepended as a *left-censored* duration; if
    it does not end with a hit, the time since the last hit is appended as a
    *right-censored* duration.

    Returns
    -------
    durations, censored : ndarray, ndarray of bool
        Empty arrays if there are no hits.
    """
    h = _hits_array(hits)
    idx = np.flatnonzero(h) + 1  # 1-based hit times
    n = len(h)
    if len(idx) == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)
    d = list(np.diff(idx).astype(float))
    c = [False] * len(d)
    if not h[0]:
        d.insert(0, float(idx[0]))
        c.insert(0, True)
    if not h[-1]:
        d.append(float(n - idx[-1]))
        c.append(True)
    return np.asarray(d, dtype=float), np.asarray(c, dtype=bool)


def _weibull_profile_ll(b: float, d: np.ndarray, cens: np.ndarray) -> float:
    """Weibull log-likelihood with the scale profiled out (closed form)."""
    n_u = int((~cens).sum())
    s = np.sum(d**b)
    if n_u == 0 or s <= 0:
        return -np.inf
    # a**b = n_u / sum(d**b) maximises the likelihood for fixed b
    log_ab = np.log(n_u / s)
    du = d[~cens]
    return n_u * (log_ab + np.log(b)) + (b - 1) * np.sum(np.log(du)) - n_u


def _duration_stat(h: np.ndarray) -> tuple[float, float]:
    d, cens = hit_durations(h)
    if int((~cens).sum()) < 1 or len(d) < 2:
        return np.nan, np.nan
    ll_exp = _weibull_profile_ll(1.0, d, cens)
    res = optimize.minimize_scalar(
        lambda lb: -_weibull_profile_ll(float(np.exp(lb)), d, cens),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    ll_w = max(-res.fun, ll_exp)
    b = float(np.exp(res.x)) if -res.fun >= ll_exp else 1.0
    return float(max(2.0 * (ll_w - ll_exp), 0.0)), b


def duration_test(hits) -> dict:
    """Christoffersen & Pelletier (2004) Weibull duration test of independence.

    Under a correct model the no-hit durations are geometric, approximated
    by the exponential (Weibull shape ``b = 1``).  ``b < 1`` means a
    decreasing hazard: breaches cluster (a breach is soon followed by
    another).  Needs at least one completed duration; otherwise the
    statistic is NaN.

    Returns
    -------
    dict
        ``stat``, ``pvalue`` (chi-square(1)), fitted ``shape`` ``b``,
        ``n_durations`` and ``n_censored``.
    """
    h = _hits_array(hits)
    stat, b = _duration_stat(h)
    d, cens = hit_durations(h)
    return {
        "stat": stat,
        "pvalue": float(stats.chi2.sf(stat, 1)) if np.isfinite(stat) else np.nan,
        "shape": b,
        "n_durations": int(len(d)),
        "n_censored": int(cens.sum()),
    }


def _dq_design(var: np.ndarray, lags: int, n: int) -> np.ndarray:
    cols = [np.ones(n - lags), var[lags:]]
    return np.column_stack(cols)


def _dq_stat(h2d: np.ndarray, var: np.ndarray, alpha: float, lags: int) -> np.ndarray:
    """Vectorised DQ statistic for each row of a 2-D hit matrix."""
    n = h2d.shape[-1]
    hit = h2d.astype(float) - alpha  # (m, n)
    y = hit[:, lags:]
    m = h2d.shape[0]
    base = _dq_design(var, lags, n)  # (n - lags, 2)
    out = np.empty(m)
    for i in range(m):
        lagged = [hit[i, lags - k : n - k] for k in range(1, lags + 1)]
        x = np.column_stack([base[:, :1], *lagged, base[:, 1:]]) if lags else base
        beta, *_ = np.linalg.lstsq(x, y[i], rcond=None)
        fitted = x @ beta
        out[i] = float(fitted @ fitted) / (alpha * (1 - alpha))
    return out


def dynamic_quantile_test(hits, var, alpha: float, lags: int = 4) -> dict:
    """Engle & Manganelli (2004) dynamic quantile (DQ) test.

    Regress ``Hit_t = 1{breach_t} - alpha`` on a constant, ``lags`` lagged
    hits and the VaR forecast.  Under a correct model ``Hit_t`` is a
    martingale difference with variance ``alpha (1 - alpha)``, so
    ``DQ = beta' X'X beta / (alpha (1 - alpha))`` is chi-square(``lags + 2``).
    A rejection means breaches were predictable: from yesterday's breaches
    (clustering) or from the VaR level itself (the model is too tight when
    risk is high, or vice versa).

    Returns
    -------
    dict
        ``stat``, ``pvalue``, ``df`` and the coefficient vector ``coef``
        (``const``, ``hit_lag1..`` , ``var``).
    """
    alpha = _check_alpha(alpha)
    h = _hits_array(hits)
    v = np.asarray(var, dtype=float).ravel()
    if np.isscalar(var) or v.size == 1:
        v = np.full(len(h), float(v.ravel()[0]))
    if len(v) != len(h):
        raise ValueError("hits and var have different lengths")
    lags = int(lags)
    if lags < 0:
        raise ValueError("lags must be >= 0")
    n = len(h)
    k = lags + 2
    if n - lags <= k:
        raise ValueError(f"need more than {lags + k} observations for lags={lags}")
    constant_var = np.ptp(v) == 0
    stat = float(_dq_stat(h[None, :], v, alpha, lags)[0])
    df = k - 1 if constant_var else k
    hit = h.astype(float) - alpha
    lagged = [hit[lags - j : n - j] for j in range(1, lags + 1)]
    x = np.column_stack([np.ones(n - lags), *lagged, v[lags:]])
    beta, *_ = np.linalg.lstsq(x, hit[lags:], rcond=None)
    names = ["const"] + [f"hit_lag{j}" for j in range(1, lags + 1)] + ["var"]
    return {
        "stat": stat,
        "pvalue": float(stats.chi2.sf(stat, df)),
        "df": df,
        "coef": dict(zip(names, beta.tolist())),
    }


def basel_traffic_light(n_exceptions: int, n: int = 250, alpha: float = 0.01) -> dict:
    """Basel traffic-light zone for an exception count.

    Zones use the binomial cumulative probability ``P(X <= x)`` under the
    promised ``alpha``: green below 95%, yellow from 95% to below 99.99%,
    red from 99.99%.  For the standard 250-day 99% case the Basel plus
    factor to the capital multiplier (3 + plus factor) is also returned;
    otherwise ``plus_factor`` is NaN.

    Returns
    -------
    dict
        ``zone``, ``cumulative_probability``, ``plus_factor`` and the zone
        boundaries ``yellow_from`` / ``red_from`` (exception counts).
    """
    alpha = _check_alpha(alpha)
    n, x = int(n), int(n_exceptions)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("need n > 0 and 0 <= n_exceptions <= n")
    cdf = float(stats.binom.cdf(x, n, alpha))
    counts = np.arange(n + 1)
    cdfs = stats.binom.cdf(counts, n, alpha)
    yellow_from = int(counts[np.argmax(cdfs >= 0.95)])
    red_from = (
        int(counts[np.argmax(cdfs >= 0.9999)]) if (cdfs >= 0.9999).any() else n + 1
    )
    zone = "green" if x < yellow_from else ("yellow" if x < red_from else "red")
    if n == 250 and np.isclose(alpha, 0.01):
        plus = BASEL_PLUS_FACTORS.get(x, 1.0)
    else:
        plus = np.nan
    return {
        "zone": zone,
        "cumulative_probability": cdf,
        "plus_factor": plus,
        "yellow_from": yellow_from,
        "red_from": red_from,
    }


def tick_loss(returns, var, alpha: float) -> pd.Series:
    """Quantile (tick / pinball) loss of a VaR forecast, per period.

    With the quantile ``q = -var``, the loss is ``(alpha - 1{r < q}) (r - q)``;
    it is non-negative, zero only when ``r == q``, and its expectation is
    minimised by the true ``alpha`` quantile, so lower mean loss is better.
    """
    alpha = _check_alpha(alpha)
    f = align_inputs(returns, var)
    q = -f["var"]
    ind = (f["returns"] < q).astype(float)
    return ((alpha - ind) * (f["returns"] - q)).rename("tick_loss")


# ---------------------------------------------------------------------------
# Full backtest
# ---------------------------------------------------------------------------


def _mc_pvalue(observed: float, simulated: np.ndarray) -> float:
    if not np.isfinite(observed):
        return np.nan
    sims = simulated[np.isfinite(simulated)]
    if sims.size == 0:
        return np.nan
    # tolerance so that ties at a discrete statistic count as ">="
    return float((1 + np.sum(sims >= observed - 1e-10)) / (1 + sims.size))


@dataclass
class VaRBacktest:
    """Result of :func:`var_backtest`."""

    data: pd.DataFrame
    alpha: float
    tests: pd.DataFrame
    traffic_light: dict
    durations: np.ndarray
    censored: np.ndarray
    level: float = 0.05
    n_sim: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def hits(self) -> pd.Series:
        return self.data["hit"]

    @property
    def n(self) -> int:
        return int(len(self.data))

    @property
    def n_exceptions(self) -> int:
        return int(self.data["hit"].sum())

    def summary(self) -> dict:
        """One-line verdict: counts, zone and which tests reject at ``level``."""
        p = self.tests["pvalue_mc"].where(
            self.tests["pvalue_mc"].notna(), self.tests["pvalue"]
        )
        rejected = [t for t, pv in p.items() if np.isfinite(pv) and pv < self.level]
        return {
            "n": self.n,
            "alpha": self.alpha,
            "exceptions": self.n_exceptions,
            "expected": self.n * self.alpha,
            "exception_rate": self.n_exceptions / self.n,
            "zone": self.traffic_light["zone"],
            "plus_factor": self.traffic_light["plus_factor"],
            "mean_tick_loss": float(self.data["tick_loss"].mean()),
            "rejected": rejected,
            "verdict": "reject" if rejected else "not rejected",
        }

    def to_markdown(self) -> str:
        """Markdown table of the tests plus a summary line."""
        s = self.summary()
        lines = [
            f"**VaR backtest** ({1 - self.alpha:.1%}, n={s['n']}): {s['exceptions']} exceptions "
            f"vs {s['expected']:.1f} expected, zone **{s['zone']}**, verdict **{s['verdict']}**",
            "",
            "| test | stat | df | p (asymptotic) | p (Monte Carlo) |",
            "|---|---|---|---|---|",
        ]
        for name, row in self.tests.iterrows():
            pmc = "" if pd.isna(row["pvalue_mc"]) else f"{row['pvalue_mc']:.4f}"
            lines.append(
                f"| {name} | {row['stat']:.3f} | {int(row['df'])} | {row['pvalue']:.4f} | {pmc} |"
            )
        return "\n".join(lines)


def var_backtest(
    returns,
    var,
    alpha: float = 0.01,
    *,
    dq_lags: int = 4,
    n_sim: int | None = None,
    level: float = 0.05,
    seed=None,
) -> VaRBacktest:
    """Run the full VaR backtest battery.

    Parameters
    ----------
    returns, var
        Realised returns and positive-loss VaR forecasts (see module docs).
    alpha : float, default 0.01
        Promised exception probability.
    dq_lags : int, default 4
        Lagged hits in the dynamic quantile regression (reduced automatically
        for very short samples).
    n_sim : int, optional
        Monte Carlo replications for finite-sample p-values (e.g. 999).
        ``None`` reports asymptotic p-values only.
    level : float, default 0.05
        Significance level used by :meth:`VaRBacktest.summary`.
    seed
        Seed for the Monte Carlo draws.

    Returns
    -------
    VaRBacktest
        ``tests`` has one row per test (``pof``, ``independence``,
        ``conditional_coverage``, ``duration``, ``dq``) with ``stat``,
        ``df``, ``pvalue`` and ``pvalue_mc``.
    """
    alpha = _check_alpha(alpha)
    f = align_inputs(returns, var)
    n = len(f)
    if n < 2:
        raise ValueError("need at least two observations")
    hit = (f["returns"] < -f["var"]).to_numpy()
    x = int(hit.sum())
    data = f.copy()
    data["hit"] = hit
    data["tick_loss"] = tick_loss(f["returns"], f["var"], alpha)
    v = f["var"].to_numpy()

    pof = kupiec_pof(n, x, alpha)
    ind = christoffersen_independence(hit)
    cc = conditional_coverage(hit, alpha)
    dur = duration_test(hit)
    lags = int(min(dq_lags, max((n - 4) // 3, 0)))
    dq = dynamic_quantile_test(hit, v, alpha, lags=lags)

    rows = {
        "pof": (pof["stat"], 1, pof["pvalue"]),
        "independence": (ind["stat"], 1, ind["pvalue"]),
        "conditional_coverage": (cc["stat"], 2, cc["pvalue"]),
        "duration": (dur["stat"], 1, dur["pvalue"]),
        "dq": (dq["stat"], dq["df"], dq["pvalue"]),
    }
    tests = pd.DataFrame(rows, index=["stat", "df", "pvalue"]).T
    tests["df"] = tests["df"].astype(int)
    tests["pvalue_mc"] = np.nan

    if n_sim:
        rng = np.random.default_rng(seed)
        sims = rng.random((int(n_sim), n)) < alpha
        xs = sims.sum(axis=1)
        tests.loc["pof", "pvalue_mc"] = _mc_pvalue(pof["stat"], _pof_stat(n, xs, alpha))
        tests.loc["independence", "pvalue_mc"] = _mc_pvalue(
            ind["stat"], _ind_stat(_transition_counts(sims))
        )
        tests.loc["conditional_coverage", "pvalue_mc"] = _mc_pvalue(
            cc["stat"], _cc_stat(sims, alpha)
        )
        tests.loc["duration", "pvalue_mc"] = _mc_pvalue(
            dur["stat"], np.array([_duration_stat(s)[0] for s in sims])
        )
        tests.loc["dq", "pvalue_mc"] = _mc_pvalue(
            dq["stat"], _dq_stat(sims, v, alpha, lags)
        )

    durations, censored = hit_durations(hit)
    return VaRBacktest(
        data=data,
        alpha=alpha,
        tests=tests,
        traffic_light=basel_traffic_light(x, n, alpha),
        durations=durations,
        censored=censored,
        level=level,
        n_sim=n_sim,
        extra={"independence": ind, "duration": dur, "dq": dq, "pof": pof},
    )


def rolling_var_backtest(
    returns, var, alpha: float = 0.01, window: int = 250
) -> pd.DataFrame:
    """Trailing-window exception count, POF p-value and traffic-light zone.

    Each row uses only the ``window`` observations ending at that date, which
    is how the Basel zone is monitored in practice.  The first
    ``window - 1`` rows are dropped.
    """
    alpha = _check_alpha(alpha)
    window = int(window)
    f = align_inputs(returns, var)
    if window < 2 or window > len(f):
        raise ValueError("window must be between 2 and the number of observations")
    hit = (f["returns"] < -f["var"]).astype(int)
    count = hit.rolling(window).sum().dropna().astype(int)
    pof = _pof_stat(window, count.to_numpy(), alpha)
    light = basel_traffic_light(0, window, alpha)
    zone = np.where(
        count < light["yellow_from"],
        "green",
        np.where(count < light["red_from"], "yellow", "red"),
    )
    out = pd.DataFrame(
        {
            "exceptions": count,
            "expected": window * alpha,
            "pof_pvalue": stats.chi2.sf(pof, 1),
            "zone": zone,
        },
        index=count.index,
    )
    out.attrs.update(
        window=window,
        alpha=alpha,
        yellow_from=light["yellow_from"],
        red_from=light["red_from"],
    )
    return out


def _newey_west_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    s = float(d @ d) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * float(d[k:] @ d[:-k]) / n
    return max(s, 0.0)


def compare_var_models(
    returns,
    models,
    alpha: float = 0.01,
    *,
    benchmark: str | None = None,
    n_sim: int | None = None,
    seed=None,
) -> pd.DataFrame:
    """Backtest and rank several VaR models on the same returns.

    Parameters
    ----------
    returns
        Realised returns.
    models : dict or DataFrame
        ``name -> var forecasts``.  Rows where any model is NaN are dropped
        so every model is scored on the same dates.
    benchmark : str, optional
        Model whose tick loss the others are tested against (default: the
        first).  ``dm_stat`` < 0 means the model beats the benchmark.
    n_sim, seed
        Passed to :func:`var_backtest`.

    Returns
    -------
    DataFrame
        One row per model, sorted by ``mean_tick_loss``: exceptions, rate,
        zone, POF / CC / duration / DQ p-values, mean tick loss and the
        Diebold-Mariano statistic and two-sided p-value vs the benchmark.
    """
    alpha = _check_alpha(alpha)
    if isinstance(models, pd.DataFrame):
        models = {c: models[c] for c in models.columns}
    if not models:
        raise ValueError("models is empty")
    names = list(models)
    benchmark = names[0] if benchmark is None else benchmark
    if benchmark not in models:
        raise KeyError(f"benchmark {benchmark!r} not in models")
    frames = {k: align_inputs(returns, v)["var"] for k, v in models.items()}
    r = align_inputs(returns, 0.0)["returns"]
    joint = pd.concat({"__r__": r, **frames}, axis=1, join="inner").dropna()
    if len(joint) < 2:
        raise ValueError("fewer than two common observations")
    losses = {k: tick_loss(joint["__r__"], joint[k], alpha).to_numpy() for k in names}
    nw_lags = int(np.floor(4 * (len(joint) / 100) ** (2 / 9)))
    out = []
    for i, k in enumerate(names):
        bt = var_backtest(
            joint["__r__"],
            joint[k],
            alpha,
            n_sim=n_sim,
            seed=None if seed is None else seed + i,
        )
        p = bt.tests["pvalue_mc"].where(
            bt.tests["pvalue_mc"].notna(), bt.tests["pvalue"]
        )
        d = losses[k] - losses[benchmark]
        if k == benchmark:
            dm, dm_p = np.nan, np.nan
        else:
            s2 = _newey_west_var(d, nw_lags)
            dm = float(d.mean() / np.sqrt(s2 / len(d))) if s2 > 0 else np.nan
            dm_p = float(2 * stats.norm.sf(abs(dm))) if np.isfinite(dm) else np.nan
        out.append(
            {
                "model": k,
                "exceptions": bt.n_exceptions,
                "rate": bt.n_exceptions / bt.n,
                "zone": bt.traffic_light["zone"],
                "pof_p": p["pof"],
                "cc_p": p["conditional_coverage"],
                "duration_p": p["duration"],
                "dq_p": p["dq"],
                "mean_tick_loss": float(losses[k].mean()),
                "dm_stat": dm,
                "dm_pvalue": dm_p,
            }
        )
    res = pd.DataFrame(out).set_index("model").sort_values("mean_tick_loss")
    res.attrs["benchmark"] = benchmark
    res.attrs["n"] = len(joint)
    return res


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def var_exceedance_plot(result: VaRBacktest, *, ax=None, figsize=(11, 4), title=None):
    """Returns with the ``-VaR`` line and breach markers."""
    fig, ax = _ax(ax, figsize)
    d = result.data
    x = d.index
    ax.bar(x, d["returns"], color="#90a4ae", width=1.0, label="return")
    ax.plot(
        x, -d["var"], color="#1565c0", lw=1.4, label=f"-VaR ({1 - result.alpha:.1%})"
    )
    hits = d[d["hit"]]
    ax.scatter(
        hits.index,
        hits["returns"],
        color="#c62828",
        s=22,
        zorder=3,
        label=f"exception ({len(hits)})",
    )
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("return / P&L")
    ax.set_title(
        title
        or f"VaR exceptions: {len(hits)} vs {result.n * result.alpha:.1f} expected"
    )
    ax.legend(loc="lower left", fontsize=8)
    return fig, ax


def traffic_light_plot(
    rolling: pd.DataFrame, *, ax=None, figsize=(11, 3.5), title=None
):
    """Trailing exception count over the green / yellow / red zone bands.

    ``rolling`` is the output of :func:`rolling_var_backtest`.
    """
    fig, ax = _ax(ax, figsize)
    window_n = float(rolling["expected"].iloc[0])
    count = rolling["exceptions"]
    if "yellow_from" in rolling.attrs:
        y_from, r_from = rolling.attrs["yellow_from"], rolling.attrs["red_from"]
    else:  # attrs lost (e.g. after slicing in old pandas): recover from the 250/1% default
        light = basel_traffic_light(0, 250, 0.01)
        y_from, r_from = light["yellow_from"], light["red_from"]
    top = max(count.max() + 2, r_from + 2)
    ax.axhspan(-0.5, y_from - 0.5, color=_ZONE_COLORS["green"], alpha=0.12)
    ax.axhspan(y_from - 0.5, r_from - 0.5, color=_ZONE_COLORS["yellow"], alpha=0.15)
    ax.axhspan(r_from - 0.5, top, color=_ZONE_COLORS["red"], alpha=0.12)
    ax.step(
        count.index,
        count,
        where="post",
        color="black",
        lw=1.3,
        label="exceptions in window",
    )
    ax.axhline(
        window_n, color="#1565c0", ls="--", lw=1, label=f"expected ({window_n:.1f})"
    )
    ax.set_ylim(-0.5, top)
    ax.set_ylabel("exceptions")
    ax.set_title(title or "Rolling exceptions and traffic-light zone")
    ax.legend(loc="upper left", fontsize=8)
    return fig, ax


def duration_plot(result: VaRBacktest, *, ax=None, figsize=(6, 4), title=None):
    """Empirical survival of no-hit durations vs the geometric null.

    Points below the null at short durations and above it at long ones
    (shape ``b < 1``) indicate clustered breaches.
    """
    fig, ax = _ax(ax, figsize)
    d = result.durations[~result.censored]
    if d.size == 0:
        ax.text(
            0.5,
            0.5,
            "no completed durations",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title(title or "Durations between exceptions")
        return fig, ax
    ds = np.sort(d)
    surv = 1 - np.arange(1, ds.size + 1) / (ds.size + 1)
    grid = np.arange(1, int(ds.max()) + 1)
    ax.step(ds, surv, where="post", color="black", label=f"empirical (n={ds.size})")
    ax.plot(
        grid,
        (1 - result.alpha) ** grid,
        color="#1565c0",
        ls="--",
        label="geometric null",
    )
    ax.set_yscale("log")
    ax.set_xlabel("days between exceptions")
    ax.set_ylabel("P(duration > d)")
    shape = result.extra.get("duration", {}).get("shape", np.nan)
    ax.set_title(title or f"Durations between exceptions (Weibull b = {shape:.2f})")
    ax.legend(fontsize=8)
    return fig, ax


def backtest_pvalue_plot(result: VaRBacktest, *, ax=None, figsize=(6, 4), title=None):
    """Horizontal bars of each test's p-value against the significance level."""
    fig, ax = _ax(ax, figsize)
    t = result.tests
    p = t["pvalue_mc"].where(t["pvalue_mc"].notna(), t["pvalue"]).fillna(1.0)
    colors = ["#c62828" if v < result.level else "#2e7d32" for v in p]
    y = np.arange(len(p))
    floor = 1e-4  # log axis: show p-values below 1e-4 at the floor
    ax.barh(y, np.clip(p.to_numpy(), floor, 1.0) - floor, left=floor, color=colors)
    if t["pvalue_mc"].notna().any():
        asym = np.clip(t["pvalue"].fillna(1.0).to_numpy(), floor, 1.0)
        ax.scatter(
            asym, y, color="black", marker="|", s=120, zorder=3, label="asymptotic"
        )
        ax.legend(fontsize=8, loc="lower right")
    ax.axvline(result.level, color="black", ls="--", lw=1)
    ax.set_yticks(y, list(p.index))
    ax.set_xscale("log")
    ax.set_xlim(floor, 1)
    ax.set_xlabel(
        "p-value" + (" (Monte Carlo)" if t["pvalue_mc"].notna().any() else "")
    )
    ax.set_title(title or "Backtest p-values")
    ax.invert_yaxis()
    return fig, ax


def model_comparison_plot(table: pd.DataFrame, *, ax=None, figsize=(7, 4), title=None):
    """Mean tick loss per model, coloured by traffic-light zone, annotated with exceptions."""
    created = ax is None
    fig, ax = _ax(ax, figsize)
    y = np.arange(len(table))
    colors = [_ZONE_COLORS.get(z, "grey") for z in table["zone"]]
    ax.barh(y, table["mean_tick_loss"].to_numpy(), color=colors)
    for i, (name, row) in enumerate(table.iterrows()):
        label = f"{int(row['exceptions'])} exc"
        if np.isfinite(row["dm_pvalue"]):
            label += f", DM p={row['dm_pvalue']:.3f}"
        ax.text(row["mean_tick_loss"], i, "  " + label, va="center", fontsize=8)
    ax.set_yticks(y, list(table.index))
    ax.invert_yaxis()
    ax.set_xlabel("mean tick loss (lower is better)")
    ax.set_title(
        title
        or f"VaR model comparison (benchmark: {table.attrs.get('benchmark', '?')})"
    )
    ax.margins(x=0.35)
    if created:
        fig.tight_layout()
    return fig, ax


def var_backtest_dashboard(
    result: VaRBacktest, *, window: int = 250, figsize=(13, 8), title=None
):
    """2x2 dashboard: exceedances, rolling traffic light, durations, p-values."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    var_exceedance_plot(result, ax=axes[0, 0])
    w = min(window, result.n)
    if w >= 2:
        traffic_light_plot(
            rolling_var_backtest(
                result.data["returns"], result.data["var"], result.alpha, window=w
            ),
            ax=axes[0, 1],
            title=f"Rolling {w}-day exceptions",
        )
    duration_plot(result, ax=axes[1, 0])
    backtest_pvalue_plot(result, ax=axes[1, 1])
    s = result.summary()
    fig.suptitle(
        title
        or f"VaR backtest: {s['exceptions']}/{s['n']} exceptions, zone {s['zone']}, {s['verdict']}",
        fontsize=12,
    )
    fig.tight_layout()
    return fig, axes
