"""Expected-shortfall backtesting.

A VaR backtest only asks *how often* losses breach the forecast quantile.  An
expected-shortfall (ES) model also promises *how bad* the breaches are on
average, and two models with the same breach count can differ wildly in
tail severity.  This module tests ES forecasts against realised P&L, both in
absolute terms (is the model right?) and comparatively (which of two models is
better?).

Conventions
-----------
``returns`` are realised P&L or returns (losses are negative).  ``var`` and
``es`` are the forecasts made *before* each period, quoted as positive loss
amounts in the same units (a 2% one-day 97.5% VaR is ``0.02``).  Scalars are
broadcast; Series are aligned on the index and rows with any NaN are dropped.
``alpha`` is the tail probability (``0.025`` for the Basel 97.5% ES).  A
violation is ``returns < -var``.

Absolute tests
--------------
- Acerbi & Szekely (2014) ``Z1`` (severity given a breach),
  ``Z2`` (frequency and severity jointly) and Acerbi & Szekely (2017)
  ``Z3`` (ranks of the whole tail).  Every statistic has expectation zero
  under a correct model; *negative* values mean risk is under-estimated.
  The tests are one-sided.
- Du & Escanciano (2017) cumulative-violation tests on the probability
  integral transforms (PITs) ``u_t = F_t(r_t)``: ``H_t = (alpha - u_t)_+ /
  alpha`` has mean ``alpha / 2`` and variance ``alpha (1/3 - alpha/4)``
  under the null.  The unconditional test checks the mean (asymptotic
  normal), the conditional test is a Box-Pierce test on the autocorrelation
  of ``H_t`` (clustered tail losses).
- Exceedance severity (McNeil & Frey 2000 in spirit): on breach days
  ``-r_t / es_t`` should average one; the one-sided bootstrap test of that
  mean is reported alongside ``Z1``.
- Basel-style traffic light from the ``Z2`` p-value (green >= 5%, yellow
  >= 0.01%, red below), plus the fixed Acerbi-Szekely ``Z2`` thresholds
  ``-0.70`` / ``-1.8`` that they found to hold approximately across
  distributions for ``alpha = 2.5%``.

The null distribution
---------------------
``Z1``-``Z3`` have no distribution-free law; Acerbi and Szekely simulate P&L
from the model's own predictive distribution.  Here the predictive
distribution is a zero-mean location-scale family (``dist="normal"`` or
``dist="t"`` with ``df`` degrees of freedom) whose scale is set each period so
that its quantile equals the supplied VaR: ``r_t = s_t Z``, ``s_t = var_t /
(-F^{-1}(alpha))``.  The same family gives the PITs for the Du-Escanciano
tests and ``Z3`` (pass ``pit=`` to use your own model's PITs instead).
Simulated p-values use ``(1 + #{sim <= obs}) / (1 + n_sim)``.

If the supplied ES is not the ES the family implies at that VaR (e.g. a
historical-simulation ES judged against a normal null) the simulated ``Z1`` /
``Z2`` are not centred at zero; :attr:`ESBacktest.es_consistency` (median of
supplied / implied ES) flags this, and the summary warns when it is off by
more than 5%.

Comparative test
----------------
:func:`fz0_loss` is the Fissler-Ziegel FZ0 loss of Patton, Ziegel & Chen
(2019), a strictly consistent scoring function for the (VaR, ES) pair: lower
average loss is better, whatever the true distribution.
:func:`compare_es_models` scores several models and runs a Diebold-Mariano
test (Newey-West variance) of each against a benchmark.

Main entry points
-----------------
- :func:`es_backtest` -> :class:`ESBacktest` (``.tests``, ``.summary()``,
  ``.traffic_light``, ``.rolling_z2()``).
- :func:`acerbi_szekely_z1`, :func:`acerbi_szekely_z2`,
  :func:`acerbi_szekely_z3`, :func:`du_escanciano_tests`,
  :func:`implied_es`, :func:`z2_traffic_light`.
- :func:`fz0_loss`, :func:`compare_es_models`.
- Plots: :func:`es_backtest_plot`, :func:`null_distribution_plot`,
  :func:`cumulative_violation_plot`, :func:`rolling_z2_plot`,
  :func:`es_backtest_dashboard`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, stats

__all__ = [
    "ESBacktest",
    "acerbi_szekely_z1",
    "acerbi_szekely_z2",
    "acerbi_szekely_z3",
    "compare_es_models",
    "cumulative_violation_plot",
    "du_escanciano_tests",
    "es_backtest",
    "es_backtest_dashboard",
    "es_backtest_plot",
    "fz0_loss",
    "implied_es",
    "null_distribution_plot",
    "rolling_z2_plot",
    "z2_traffic_light",
]

_AS_Z2_YELLOW = -0.70
_AS_Z2_RED = -1.8


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 0.5:
        raise ValueError(
            f"alpha is the tail probability and must be in (0, 0.5), got {alpha}"
        )
    return alpha


def _align(returns, var, es) -> pd.DataFrame:
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError("returns must be one series of P&L, not a table")
        returns = returns.iloc[:, 0]
    r = (
        returns
        if isinstance(returns, pd.Series)
        else pd.Series(np.asarray(returns, float).ravel())
    )
    r = r.astype(float)

    def _as_series(x, name):
        if np.isscalar(x):
            return pd.Series(float(x), index=r.index)
        if isinstance(x, pd.Series):
            return (
                x.astype(float).reindex(r.index)
                if isinstance(returns, pd.Series)
                else x.astype(float)
            )
        arr = np.asarray(x, float).ravel()
        if arr.size != len(r):
            raise ValueError(f"{name} has {arr.size} values but returns has {len(r)}")
        return pd.Series(arr, index=r.index)

    df = pd.DataFrame(
        {"ret": r, "var": _as_series(var, "var"), "es": _as_series(es, "es")}
    )
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if df.empty:
        raise ValueError("no complete (return, var, es) rows")
    if (df["var"] <= 0).any():
        raise ValueError(
            "var must be a positive loss amount (pass -quantile if you have return quantiles)"
        )
    if (df["es"] < df["var"] - 1e-12).any():
        raise ValueError(
            "es must be >= var on every row (ES is the mean loss beyond VaR)"
        )
    return df


def _std_quantile(alpha: float, dist: str, df: float | None) -> float:
    """Return ``F^{-1}(alpha)`` (negative) of the standard family."""
    if dist == "normal":
        return float(stats.norm.ppf(alpha))
    if dist == "t":
        if df is None or df <= 1:
            raise ValueError("dist='t' needs df > 1 (ES is infinite otherwise)")
        return float(stats.t.ppf(alpha, df))
    raise ValueError(f"dist must be 'normal' or 't', got {dist!r}")


def _std_es(alpha: float, dist: str, df: float | None) -> float:
    """Return the ES (positive) of the standard family at tail probability ``alpha``."""
    q = _std_quantile(alpha, dist, df)
    if dist == "normal":
        return float(stats.norm.pdf(q) / alpha)
    return float((df + q * q) / (df - 1) * stats.t.pdf(q, df) / alpha)


def _cdf(x, dist, df):
    return stats.norm.cdf(x) if dist == "normal" else stats.t.cdf(x, df)


def _ppf(u, dist, df):
    return stats.norm.ppf(u) if dist == "normal" else stats.t.ppf(u, df)


def _rvs(size, dist, df, rng):
    return rng.standard_normal(size) if dist == "normal" else rng.standard_t(df, size)


def implied_es(var, alpha: float, dist: str = "normal", df: float | None = None):
    """ES implied by a zero-mean location-scale family at a given VaR.

    ``implied_es(0.02, 0.025)`` is the normal ES whose 97.5% VaR is 2%
    (``0.02 * 1.1906``).  Accepts scalars, arrays or Series.
    """
    alpha = _check_alpha(alpha)
    ratio = _std_es(alpha, dist, df) / -_std_quantile(alpha, dist, df)
    if isinstance(var, pd.Series):
        return var.astype(float) * ratio
    out = np.asarray(var, float) * ratio
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# statistics (plain arrays; vectorised over a leading simulation axis)
# ---------------------------------------------------------------------------


def _z1(r, var, es):
    r, var, es = np.broadcast_arrays(*(np.asarray(a, float) for a in (r, var, es)))
    hit = r < -var
    n = hit.sum(axis=-1)
    s = np.where(hit, r / es, 0.0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.where(n > 0, n, 1) + 1.0, np.nan)


def _z2(r, var, es, alpha):
    r, var, es = np.broadcast_arrays(*(np.asarray(a, float) for a in (r, var, es)))
    hit = r < -var
    t = r.shape[-1]
    return np.where(hit, r / es, 0.0).sum(axis=-1) / (t * alpha) + 1.0


def _es_hat_tail(y_sorted, k):
    """Return ``-mean`` of the ``k`` smallest values along the last axis."""
    return -y_sorted[..., :k].mean(axis=-1)


def _z3_expected(t: int, k: int, dist: str, df: float | None) -> float:
    """``E[ES_hat]`` of ``t`` iid draws from the standard family.

    ``E[Y_(i:t)] = int F^{-1}(p) Beta(i, t + 1 - i)(p) dp`` for the ``k``
    smallest order statistics.
    """
    total = 0.0
    for i in range(1, k + 1):
        b = stats.beta(i, t + 1 - i)
        lo, hi = b.ppf(1e-12), b.ppf(1 - 1e-12)
        val, _ = integrate.quad(
            lambda p: _ppf(p, dist, df) * b.pdf(p), lo, hi, limit=200
        )
        total += val
    return -total / k


def _z3_from_pit(u, alpha, dist, df, expected=None):
    u = np.asarray(u, float)
    t = u.shape[-1]
    k = int(np.floor(t * alpha))
    if k < 1:
        return np.full(u.shape[:-1], np.nan), np.nan
    y = np.sort(_ppf(np.clip(u, 1e-15, 1 - 1e-15), dist, df), axis=-1)
    if expected is None:
        expected = _z3_expected(t, k, dist, df)
    return -_es_hat_tail(y, k) / expected + 1.0, expected


def _de_h(u, alpha):
    u = np.asarray(u, float)
    return np.where(u <= alpha, (alpha - u) / alpha, 0.0)


def _de_stats(u, alpha, lags):
    """Return the Du-Escanciano unconditional z and Box-Pierce C(lags)."""
    h = _de_h(u, alpha) - alpha / 2.0
    n = h.shape[-1]
    sd = np.sqrt(alpha * (1.0 / 3.0 - alpha / 4.0))
    z = np.sqrt(n) * h.mean(axis=-1) / sd
    g0 = (h * h).mean(axis=-1)
    c = np.zeros_like(z, dtype=float)
    for j in range(1, lags + 1):
        gj = (h[..., j:] * h[..., :-j]).sum(axis=-1) / (n - j)
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = np.where(g0 > 0, gj / np.where(g0 > 0, g0, 1.0), 0.0)
        c = c + rho * rho
    return z, n * c


def acerbi_szekely_z1(returns, var, es) -> float:
    """Acerbi-Szekely ``Z1``: mean ``r_t / es_t`` over breach days, plus one.

    Zero when breaches are as severe as the ES promised, negative when they
    are worse.  NaN when there are no breaches (``Z1`` tests severity only;
    pair it with a frequency test or use ``Z2``).
    """
    d = _align(returns, var, es)
    return float(_z1(d["ret"].to_numpy(), d["var"].to_numpy(), d["es"].to_numpy()))


def acerbi_szekely_z2(returns, var, es, alpha: float) -> float:
    """Acerbi-Szekely ``Z2 = sum(r_t 1{breach} / (T alpha es_t)) + 1``.

    Tests breach frequency and severity together; negative = under-estimated
    risk.  Zero breaches give ``Z2 = 1``.
    """
    alpha = _check_alpha(alpha)
    d = _align(returns, var, es)
    return float(
        _z2(d["ret"].to_numpy(), d["var"].to_numpy(), d["es"].to_numpy(), alpha)
    )


def _pit(d: pd.DataFrame, alpha, dist, df, pit):
    if pit is not None:
        if isinstance(pit, pd.Series):
            u = pit.astype(float).reindex(d.index).to_numpy()
        else:
            u = np.asarray(pit, float).ravel()
            if u.size != len(d):
                raise ValueError(
                    f"pit has {u.size} values but there are {len(d)} complete rows"
                )
        if np.isnan(u).any() or (u < 0).any() or (u > 1).any():
            raise ValueError(
                "pit values must be in [0, 1] with no NaN on the complete rows"
            )
        return u
    scale = d["var"].to_numpy() / -_std_quantile(alpha, dist, df)
    return np.asarray(_cdf(d["ret"].to_numpy() / scale, dist, df), float)


def acerbi_szekely_z3(
    returns, var, alpha: float, dist: str = "normal", df: float | None = None, pit=None
) -> float:
    """Acerbi-Szekely (2017) ``Z3`` from the PITs of the predictive family.

    Compares the empirical ES of the transformed PITs ``F^{-1}(u_t)`` (the
    ``floor(T alpha)`` worst) with its exact expectation under the null.  Only
    the PITs matter, so ``es`` is not needed.  NaN when ``T alpha < 1``.
    """
    alpha = _check_alpha(alpha)
    d = _align(returns, var, var)
    u = _pit(d, alpha, dist, df, pit)
    val, _ = _z3_from_pit(u, alpha, dist, df)
    return float(val)


def du_escanciano_tests(
    returns,
    var,
    alpha: float,
    dist: str = "normal",
    df: float | None = None,
    pit=None,
    lags: int = 5,
) -> pd.DataFrame:
    """Du-Escanciano (2017) unconditional and conditional ES backtests.

    Returns a table with the statistic and asymptotic p-value of the
    unconditional test (``z``; one-sided p for under-estimated risk and the
    two-sided p) and the Box-Pierce conditional test ``C(lags)`` (chi-square
    with ``lags`` degrees of freedom).
    """
    alpha = _check_alpha(alpha)
    d = _align(returns, var, var)
    u = _pit(d, alpha, dist, df, pit)
    if lags < 1 or lags >= len(u):
        raise ValueError("lags must be >= 1 and less than the number of observations")
    z, c = _de_stats(u, alpha, lags)
    rows = [
        {
            "test": "DE unconditional",
            "statistic": float(z),
            "p_value": float(stats.norm.sf(z)),
            "p_two_sided": float(2 * stats.norm.sf(abs(z))),
        },
        {
            "test": f"DE conditional C({lags})",
            "statistic": float(c),
            "p_value": float(stats.chi2.sf(c, lags)),
            "p_two_sided": np.nan,
        },
    ]
    return pd.DataFrame(rows).set_index("test")


def z2_traffic_light(z2: float, alpha: float = 0.025) -> str:
    """Acerbi-Szekely fixed ``Z2`` zones: green > -0.70 >= yellow > -1.8 >= red.

    The thresholds were derived for ``alpha = 2.5%`` (Basel ES); for other
    levels use the simulated p-value zones of :class:`ESBacktest` instead.
    """
    if not np.isclose(alpha, 0.025):
        raise ValueError(
            "the fixed Z2 thresholds are only calibrated for alpha = 0.025"
        )
    if np.isnan(z2):
        return "n/a"
    if z2 > _AS_Z2_YELLOW:
        return "green"
    if z2 > _AS_Z2_RED:
        return "yellow"
    return "red"


def _zone(p: float) -> str:
    if np.isnan(p):
        return "n/a"
    if p >= 0.05:
        return "green"
    if p >= 1e-4:
        return "yellow"
    return "red"


# ---------------------------------------------------------------------------
# full backtest
# ---------------------------------------------------------------------------


@dataclass
class ESBacktest:
    """Result of :func:`es_backtest`.

    ``data`` holds one row per period: ``ret``, ``var``, ``es``, ``breach``,
    ``severity`` (``-ret / es`` on breach days, NaN otherwise), ``pit`` and
    ``H`` (the Du-Escanciano cumulative-violation term).  ``tests`` holds every
    statistic with its p-value(s); ``null`` the simulated null draws of
    ``Z1``/``Z2``/``Z3``.
    """

    data: pd.DataFrame
    alpha: float
    dist: str
    df: float | None
    tests: pd.DataFrame
    null: dict[str, np.ndarray] = field(repr=False)
    es_consistency: float = np.nan
    n_sim: int = 0
    pit_source: str = "family"

    @property
    def n(self) -> int:
        return len(self.data)

    @property
    def breaches(self) -> int:
        return int(self.data["breach"].sum())

    @property
    def traffic_light(self) -> str:
        """Zone from the simulated one-sided ``Z2`` p-value (Basel-style cut-offs)."""
        return _zone(float(self.tests.loc["Z2", "p_sim"]))

    def rolling_z2(self, window: int = 250) -> pd.Series:
        """``Z2`` over a trailing window (NaN until ``window`` periods are in)."""
        if window < 2 or window > self.n:
            raise ValueError("window must be between 2 and the number of observations")
        d = self.data
        term = np.where(d["breach"], d["ret"] / d["es"], 0.0)
        s = pd.Series(term, index=d.index).rolling(window).sum()
        return s / (window * self.alpha) + 1.0

    def summary(self) -> pd.Series:
        sev = self.data["severity"].dropna()
        z2 = float(self.tests.loc["Z2", "statistic"])
        out = {
            "observations": self.n,
            "alpha": self.alpha,
            "null": self.dist if self.dist == "normal" else f"t({self.df:g})",
            "pit_source": self.pit_source,
            "breaches": self.breaches,
            "expected_breaches": self.n * self.alpha,
            "breach_rate": self.breaches / self.n,
            "mean_severity": float(sev.mean()) if len(sev) else np.nan,
            "worst_severity": float(sev.max()) if len(sev) else np.nan,
            "Z1": float(self.tests.loc["Z1", "statistic"]),
            "Z1_p": float(self.tests.loc["Z1", "p_sim"]),
            "Z2": z2,
            "Z2_p": float(self.tests.loc["Z2", "p_sim"]),
            "Z3": float(self.tests.loc["Z3", "statistic"]),
            "Z3_p": float(self.tests.loc["Z3", "p_sim"]),
            "traffic_light": self.traffic_light,
            "es_consistency": self.es_consistency,
        }
        if np.isclose(self.alpha, 0.025):
            out["z2_fixed_zone"] = z2_traffic_light(z2, self.alpha)
        if np.isfinite(self.es_consistency) and abs(self.es_consistency - 1) > 0.05:
            out["warning"] = (
                f"supplied ES is {self.es_consistency:.2f}x the ES the {out['null']} null "
                "implies at the supplied VaR; simulated Z1/Z2 p-values test that pair jointly"
            )
        return pd.Series(out, dtype=object)


def _bootstrap_mean_p(x: np.ndarray, mu0: float, n_boot: int, rng) -> float:
    """One-sided (mean > mu0) centred-bootstrap p-value (Efron & Tibshirani)."""
    x = np.asarray(x, float)
    if x.size < 2:
        return np.nan
    obs = x.mean() - mu0
    sd = x.std(ddof=1)
    if sd == 0:
        return 0.0 if obs > 0 else 1.0
    t_obs = obs / (sd / np.sqrt(x.size))
    xc = x - x.mean()
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    b = xc[idx]
    t_b = b.mean(axis=1) / (b.std(axis=1, ddof=1) / np.sqrt(x.size) + 1e-300)
    return float((1 + np.sum(t_b >= t_obs)) / (1 + n_boot))


def es_backtest(
    returns,
    var,
    es,
    alpha: float = 0.025,
    dist: str = "normal",
    df: float | None = None,
    pit=None,
    n_sim: int = 2000,
    lags: int = 5,
    seed: int | None = 0,
    chunk: int = 500,
) -> ESBacktest:
    """Backtest an ES model: Acerbi-Szekely Z1/Z2/Z3, Du-Escanciano, severity.

    Parameters
    ----------
    returns, var, es
        Realised P&L and the ex-ante VaR / ES forecasts (positive losses).
    alpha
        Tail probability (0.025 = 97.5% ES).
    dist, df
        Predictive family for the null and the PITs (see module docstring).
    pit
        Optional PITs ``u_t = F_t(r_t)`` from your own model; they replace the
        family PITs in the Du-Escanciano tests and ``Z3``.
    n_sim
        Monte Carlo draws for the null distributions (0 disables simulation;
        the simulated p-values are then NaN).
        The smallest attainable p-value is ``1 / (n_sim + 1)``, so the red zone
        (p < 0.01%) needs ``n_sim >= 10_000``.
    lags
        Lags of the Du-Escanciano conditional test.
    """
    alpha = _check_alpha(alpha)
    d = _align(returns, var, es)
    r, v, e = (d[c].to_numpy() for c in ("ret", "var", "es"))
    t = len(d)
    q = _std_quantile(alpha, dist, df)
    scale = v / -q
    u = _pit(d, alpha, dist, df, pit)
    rng = np.random.default_rng(seed)

    breach = r < -v
    data = d.copy()
    data["breach"] = breach
    data["severity"] = np.where(breach, -r / e, np.nan)
    data["pit"] = u
    data["H"] = _de_h(u, alpha)

    z1 = float(_z1(r, v, e))
    z2 = float(_z2(r, v, e, alpha))
    z3, z3_expected = _z3_from_pit(u, alpha, dist, df)
    z3 = float(z3)
    de_z, de_c = _de_stats(u, alpha, lags) if 1 <= lags < t else (np.nan, np.nan)

    null = {
        "Z1": np.array([]),
        "Z2": np.array([]),
        "Z3": np.array([]),
        "DE": np.array([]),
        "C": np.array([]),
    }
    if n_sim > 0:
        parts = {k: [] for k in null}
        done = 0
        while done < n_sim:
            m = min(chunk, n_sim - done)
            zs = _rvs((m, t), dist, df, rng)
            rs = zs * scale
            parts["Z1"].append(_z1(rs, v, e))
            parts["Z2"].append(_z2(rs, v, e, alpha))
            us = rng.uniform(size=(m, t))
            parts["Z3"].append(
                _z3_from_pit(us, alpha, dist, df, z3_expected)[0]
                if np.isfinite(z3_expected)
                else np.full(m, np.nan)
            )
            if 1 <= lags < t:
                a, b = _de_stats(us, alpha, lags)
                parts["DE"].append(a)
                parts["C"].append(b)
            done += m
        null = {k: (np.concatenate(p) if p else np.array([])) for k, p in parts.items()}

    def _p_left(obs, sims):
        sims = sims[np.isfinite(sims)]
        if not np.isfinite(obs) or sims.size == 0:
            return np.nan
        return float((1 + np.sum(sims <= obs)) / (1 + sims.size))

    def _p_right(obs, sims):
        sims = sims[np.isfinite(sims)]
        if not np.isfinite(obs) or sims.size == 0:
            return np.nan
        return float((1 + np.sum(sims >= obs)) / (1 + sims.size))

    sev = data["severity"].dropna().to_numpy()
    rows = [
        {
            "test": "Z1",
            "statistic": z1,
            "p_value": np.nan,
            "p_sim": _p_left(z1, null["Z1"]),
        },
        {
            "test": "Z2",
            "statistic": z2,
            "p_value": np.nan,
            "p_sim": _p_left(z2, null["Z2"]),
        },
        {
            "test": "Z3",
            "statistic": z3,
            "p_value": np.nan,
            "p_sim": _p_left(z3, null["Z3"]),
        },
        {
            "test": "DE unconditional",
            "statistic": float(de_z),
            "p_value": float(stats.norm.sf(de_z)) if np.isfinite(de_z) else np.nan,
            "p_sim": _p_right(float(de_z), null["DE"]),
        },
        {
            "test": f"DE conditional C({lags})",
            "statistic": float(de_c),
            "p_value": (
                float(stats.chi2.sf(de_c, lags)) if np.isfinite(de_c) else np.nan
            ),
            "p_sim": _p_right(float(de_c), null["C"]),
        },
        {
            "test": "severity mean",
            "statistic": float(sev.mean()) if sev.size else np.nan,
            "p_value": _bootstrap_mean_p(sev, 1.0, 2000, rng) if sev.size else np.nan,
            "p_sim": np.nan,
        },
        {
            "test": "breach count",
            "statistic": float(breach.sum()),
            "p_value": float(stats.binom.sf(breach.sum() - 1, t, alpha)),
            "p_sim": np.nan,
        },
    ]
    tests = pd.DataFrame(rows).set_index("test")
    tests["zone"] = [
        _zone(p) if name in ("Z1", "Z2", "Z3") else ""
        for name, p in zip(tests.index, tests["p_sim"])
    ]
    consistency = float(np.median(e / implied_es(v, alpha, dist, df)))
    return ESBacktest(
        data=data,
        alpha=alpha,
        dist=dist,
        df=df,
        tests=tests,
        null=null,
        es_consistency=consistency,
        n_sim=int(n_sim),
        pit_source="family" if pit is None else "user",
    )


# ---------------------------------------------------------------------------
# comparative backtest
# ---------------------------------------------------------------------------


def fz0_loss(returns, var, es, alpha: float = 0.025) -> pd.Series:
    """Per-period FZ0 loss of Patton, Ziegel & Chen (2019).

    With ``v = -var`` and ``e = -es`` (the negative quantile and tail mean),
    ``L = -1{r <= v}(v - r) / (alpha e) + v / e + log(-e) - 1``.  Strictly
    consistent for (VaR, ES) jointly, so a lower mean loss is a better model.
    """
    alpha = _check_alpha(alpha)
    d = _align(returns, var, es)
    v, e, r = -d["var"], -d["es"], d["ret"]
    hit = (r <= v).astype(float)
    loss = -hit * (v - r) / (alpha * e) + v / e + np.log(-e) - 1.0
    return loss.rename("fz0")


def _newey_west_var(x: np.ndarray, lags: int | None = None) -> float:
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    v = x @ x / n
    for j in range(1, lags + 1):
        w = 1 - j / (lags + 1)
        v += 2 * w * (x[j:] @ x[:-j]) / n
    return max(v, 0.0)


def compare_es_models(
    returns,
    models: Mapping[str, tuple],
    alpha: float = 0.025,
    benchmark: str | None = None,
    n_sim: int = 1000,
    dist: str = "normal",
    df: float | None = None,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Score several (VaR, ES) models on the same P&L.

    ``models`` maps a name to ``(var, es)`` or ``(var, es, dist, df)``; the
    optional pair sets that model's own predictive family for the ``Z1``/``Z2``
    null (otherwise ``dist``/``df`` apply to every model).  For each model the table gives
    the breach count, ``Z1``/``Z2`` with simulated p-values, the mean FZ0 loss
    and a Diebold-Mariano test (Newey-West) of its loss against
    ``benchmark`` (default: the first model).  ``dm_stat < 0`` means lower
    loss than the benchmark; ``dm_p`` is two-sided.  Rows are compared on
    the periods where every model has a forecast.
    """
    if not models:
        raise ValueError("models is empty")
    alpha = _check_alpha(alpha)
    names = list(models)
    benchmark = names[0] if benchmark is None else benchmark
    if benchmark not in models:
        raise KeyError(f"benchmark {benchmark!r} is not one of the models")
    spec = {}
    for n in names:
        m = tuple(models[n])
        if len(m) == 2:
            spec[n] = (m[0], m[1], dist, df)
        elif len(m) == 4:
            spec[n] = m
        else:
            raise ValueError(f"model {n!r} must be (var, es) or (var, es, dist, df)")
    frames = {n: _align(returns, spec[n][0], spec[n][1]) for n in names}
    common = frames[names[0]].index
    for f in frames.values():
        common = common.intersection(f.index)
    if len(common) == 0:
        raise ValueError("the models share no complete periods")
    losses = {}
    rows = []
    for n in names:
        f = frames[n].loc[common]
        losses[n] = fz0_loss(f["ret"], f["var"], f["es"], alpha).to_numpy()
        bt = es_backtest(
            f["ret"],
            f["var"],
            f["es"],
            alpha,
            dist=spec[n][2],
            df=spec[n][3],
            n_sim=n_sim,
            seed=seed,
        )
        rows.append(
            {
                "model": n,
                "null": bt.summary()["null"],
                "breaches": bt.breaches,
                "expected_breaches": bt.n * alpha,
                "Z1": bt.tests.loc["Z1", "statistic"],
                "Z1_p": bt.tests.loc["Z1", "p_sim"],
                "Z2": bt.tests.loc["Z2", "statistic"],
                "Z2_p": bt.tests.loc["Z2", "p_sim"],
                "zone": bt.traffic_light,
                "fz0_mean": float(np.mean(losses[n])),
            }
        )
    out = pd.DataFrame(rows).set_index("model")
    dm, dp = [], []
    for n in names:
        diff = losses[n] - losses[benchmark]
        if n == benchmark or np.allclose(diff, 0):
            dm.append(np.nan)
            dp.append(np.nan)
            continue
        var_ = _newey_west_var(diff)
        stat = np.mean(diff) / np.sqrt(var_ / diff.size) if var_ > 0 else np.nan
        dm.append(float(stat))
        dp.append(float(2 * stats.norm.sf(abs(stat))) if np.isfinite(stat) else np.nan)
    out["dm_stat"] = dm
    out["dm_p"] = dp
    out["rank"] = out["fz0_mean"].rank(method="min").astype(int)
    out.attrs["benchmark"] = benchmark
    out.attrs["periods"] = len(common)
    return out


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

_ZONE_COLOURS = {
    "green": "#2e7d32",
    "yellow": "#f9a825",
    "red": "#c62828",
    "n/a": "#757575",
}


def _get_ax(ax, figsize=(10, 4)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def es_backtest_plot(bt: ESBacktest, ax=None, title: str | None = None):
    """Realised P&L against ``-VaR`` and ``-ES`` with breaches sized by severity."""
    fig, ax = _get_ax(ax)
    d = bt.data
    x = d.index
    ax.bar(x, d["ret"], color="#90a4ae", width=1.0, label="P&L")
    ax.plot(x, -d["var"], color="#1565c0", lw=1.2, label=f"-VaR ({1 - bt.alpha:.1%})")
    ax.plot(x, -d["es"], color="#6a1b9a", lw=1.2, ls="--", label="-ES")
    b = d[d["breach"]]
    if len(b):
        sev = b["severity"].to_numpy()
        colours = np.where(sev > 1, "#c62828", "#ef6c00")
        ax.scatter(
            b.index,
            b["ret"],
            s=20 + 40 * np.clip(sev, 0, 4),
            c=colours,
            zorder=3,
            edgecolor="black",
            linewidth=0.4,
            label="breach (red: beyond ES)",
        )
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(
        title
        or f"ES backtest: {bt.breaches} breaches vs {bt.n * bt.alpha:.1f} expected"
    )
    ax.set_ylabel("P&L")
    ax.legend(loc="lower left", fontsize=8)
    return fig, ax


def null_distribution_plot(bt: ESBacktest, stat: str = "Z2", ax=None):
    """Histogram of the simulated null for ``Z1``/``Z2``/``Z3`` with the observed value."""
    if stat not in ("Z1", "Z2", "Z3"):
        raise ValueError("stat must be 'Z1', 'Z2' or 'Z3'")
    sims = bt.null.get(stat, np.array([]))
    sims = sims[np.isfinite(sims)]
    if sims.size == 0:
        raise ValueError("no simulated null draws (run es_backtest with n_sim > 0)")
    fig, ax = _get_ax(ax, (6, 4))
    obs = float(bt.tests.loc[stat, "statistic"])
    p = float(bt.tests.loc[stat, "p_sim"])
    ax.hist(
        sims,
        bins=60,
        color="#b0bec5",
        edgecolor="white",
        density=True,
        label="null (simulated)",
    )
    q5, q01 = (
        np.quantile(sims, [0.05, 1e-4])
        if sims.size >= 10000
        else (np.quantile(sims, 0.05), np.nan)
    )
    ax.axvline(
        q5, color=_ZONE_COLOURS["yellow"], lw=1.2, ls=":", label="5% critical value"
    )
    if np.isfinite(q01):
        ax.axvline(
            q01,
            color=_ZONE_COLOURS["red"],
            lw=1.2,
            ls=":",
            label="0.01% critical value",
        )
    zone = bt.tests.loc[stat, "zone"]
    if np.isfinite(obs):
        ax.axvline(
            obs,
            color=_ZONE_COLOURS.get(zone, "black"),
            lw=2.2,
            label=f"observed {obs:.2f} (p={p:.3f})",
        )
    ax.set_title(f"{stat} under the {bt.summary()['null']} null")
    ax.set_xlabel(stat)
    ax.legend(fontsize=8)
    return fig, ax


def cumulative_violation_plot(bt: ESBacktest, ax=None, level: float = 0.95):
    """Du-Escanciano cumulative violation path ``sum(H_t - alpha/2)`` with a pointwise band.

    Under the null the path is a mean-zero random walk with step variance
    ``alpha (1/3 - alpha/4)``; a path drifting above the band means tail
    losses are larger or more frequent than the model allows.
    """
    fig, ax = _get_ax(ax)
    d = bt.data
    path = np.cumsum(d["H"].to_numpy() - bt.alpha / 2.0)
    t = np.arange(1, len(d) + 1)
    sd = np.sqrt(bt.alpha * (1 / 3 - bt.alpha / 4))
    zc = stats.norm.ppf(0.5 + level / 2)
    ax.plot(d.index, path, color="#6a1b9a", lw=1.4, label="cumulative H - alpha/2")
    ax.fill_between(
        d.index,
        -zc * sd * np.sqrt(t),
        zc * sd * np.sqrt(t),
        color="#cfd8dc",
        alpha=0.6,
        label=f"{level:.0%} band under the null",
    )
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("Cumulative tail violations (Du-Escanciano)")
    ax.legend(loc="upper left", fontsize=8)
    return fig, ax


def rolling_z2_plot(bt: ESBacktest, window: int = 250, ax=None):
    """Trailing-window ``Z2`` with the Acerbi-Szekely -0.70 / -1.8 zones."""
    fig, ax = _get_ax(ax)
    z = bt.rolling_z2(window)
    ax.axhspan(
        _AS_Z2_YELLOW,
        max(1.05, float(np.nanmax(z)) + 0.05 if z.notna().any() else 1.05),
        color=_ZONE_COLOURS["green"],
        alpha=0.08,
    )
    ax.axhspan(_AS_Z2_RED, _AS_Z2_YELLOW, color=_ZONE_COLOURS["yellow"], alpha=0.12)
    lo = min(
        _AS_Z2_RED - 0.5,
        float(np.nanmin(z)) - 0.1 if z.notna().any() else _AS_Z2_RED - 0.5,
    )
    ax.axhspan(lo, _AS_Z2_RED, color=_ZONE_COLOURS["red"], alpha=0.1)
    ax.plot(z.index, z, color="#37474f", lw=1.3, label=f"Z2, trailing {window}")
    ax.axhline(0, color="black", lw=0.6)
    note = "" if np.isclose(bt.alpha, 0.025) else " (zones calibrated for alpha=2.5%)"
    ax.set_title(f"Rolling Z2{note}")
    ax.legend(loc="lower left", fontsize=8)
    return fig, ax


def es_backtest_dashboard(
    returns,
    var,
    es,
    alpha: float = 0.025,
    window: int = 250,
    figsize=(14, 9),
    **kwargs,
):
    """Four-panel ES backtest: P&L vs forecasts, rolling Z2, Z2 null, cumulative violations.

    Extra keyword arguments go to :func:`es_backtest`.  Returns ``(fig, bt)``.
    """
    bt = es_backtest(returns, var, es, alpha=alpha, **kwargs)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    es_backtest_plot(bt, ax=axes[0, 0])
    if bt.n >= window:
        rolling_z2_plot(bt, window=window, ax=axes[0, 1])
    else:
        axes[0, 1].text(
            0.5, 0.5, f"fewer than {window} periods", ha="center", va="center"
        )
        axes[0, 1].set_axis_off()
    if bt.null["Z2"].size:
        null_distribution_plot(bt, "Z2", ax=axes[1, 0])
    else:
        axes[1, 0].text(0.5, 0.5, "no simulation (n_sim=0)", ha="center", va="center")
        axes[1, 0].set_axis_off()
    cumulative_violation_plot(bt, ax=axes[1, 1])
    s = bt.summary()
    fig.suptitle(
        f"Expected shortfall backtest: Z2 = {s['Z2']:.2f} (p = {s['Z2_p']:.3f}), zone {s['traffic_light']}",
        fontsize=12,
    )
    fig.tight_layout()
    return fig, bt
