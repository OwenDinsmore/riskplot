"""Mortality and longevity risk with the Lee-Carter model.

How fast is mortality improving, how uncertain is that trend, and what does
it cost an annuity book if people live longer than expected?  This module
fits the Lee-Carter (1992) model to an age x year table of central death
rates, forecasts the period index with a random walk with drift (with drift
and volatility parameter uncertainty), turns projected rates into period and
cohort life expectancies and whole-life annuity values, simulates the
annuity value distribution and compares a run-off 99.5% quantile with the
Solvency II style longevity shock (a permanent 20% fall in mortality rates).

Conventions
-----------
Inputs are ``pandas.DataFrame`` objects with **ages as the index** (integer,
consecutive, step 1) and **calendar years as the columns**: either a table of
central death rates ``m[x, t]`` or a pair of tables of deaths ``D[x, t]`` and
central exposures ``E[x, t]`` (person-years), so that ``m = D / E``.  Use
:func:`mortality_from_long` to pivot a long table.  The highest age is
treated as an open interval when computing life expectancies and annuities
(constant force of mortality beyond it), so fit to as high an age as the
data supports (ideally 100+).

Lee-Carter
----------
``log m[x, t] = a_x + b_x * k_t + e[x, t]`` with the usual identification
``sum_x b_x = 1`` and ``sum_t k_t = 0`` (so ``a_x`` is the average log rate).
``b_x`` and ``k_t`` come from the leading singular vectors of the centred
log-rate matrix; the share of variance explained by that first component is
reported.  When deaths and exposures are given, ``k_t`` is by default
re-estimated (Lee & Carter's second stage) so that fitted deaths reproduce
observed total deaths in every year, then re-centred.  Residuals are Poisson
deviance residuals (log-rate residuals when only rates are given).

Forecasting
-----------
``k_{T+h} = k_T + h * theta + sum of h N(0, sigma^2)`` shocks, with
``theta = (k_T - k_1) / (T - 1)`` and ``sigma^2`` the variance of the year
on year changes about ``theta`` (``T - 2`` degrees of freedom).  The
analytic forecast variance ``h sigma^2 + h^2 sigma^2 / (T - 1)`` includes the
drift's estimation error.  Simulations optionally draw parameters first:
``sigma^2 ~ sigma_hat^2 (T - 2) / chi2(T - 2)`` and
``theta ~ N(theta_hat, sigma^2 / (T - 1))``.

Life tables and annuities
-------------------------
Constant force of mortality within each year of age: ``p_x = exp(-m_x)``.
Life expectancy ``e_x = sum_t l_t (1 - p_t) / m_t`` with an open last
interval ``l_last / m_last``.  A whole-life annuity of 1 paid annually in
arrears while the annuitant is alive is ``sum_{t >= 1} v^t l_t`` with
``v = 1 / (1 + rate)``; beyond the last fitted age the survival curve keeps
the last age's rate, which gives a closed-form geometric tail.  Cohort
measures follow the diagonal: age ``x + s`` in forecast year ``T + 1 + s``.

Plots
-----
:func:`parameter_plot`, :func:`kappa_fan_plot`, :func:`residual_heatmap`,
:func:`life_expectancy_plot`, :func:`annuity_distribution_plot` and the 2x2
:func:`longevity_dashboard`.  All return ``(fig, ax)`` (``(fig, axes)`` for
the multi-panel ones).

References
----------
Lee, R. D. & Carter, L. R. (1992). Modeling and forecasting U.S. mortality.
JASA 87(419).
Brouhns, N., Denuit, M. & Vermunt, J. K. (2002). A Poisson log-bilinear
regression approach to the construction of projected lifetables. IME 31(3).
EIOPA (2014). Technical specification for the preparatory phase, SCR.7.5
(life longevity risk: 20% permanent decrease in mortality rates).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "LeeCarter",
    "AnnuityResult",
    "simulate_mortality",
    "mortality_from_long",
    "lee_carter",
    "forecast_kappa",
    "simulate_kappa",
    "projected_rates",
    "life_expectancy",
    "annuity_value",
    "period_life_expectancy",
    "life_expectancy_forecast",
    "cohort_rates",
    "cohort_life_expectancy",
    "annuity_distribution",
    "longevity_shock",
    "backtest",
    "parameter_plot",
    "kappa_fan_plot",
    "residual_heatmap",
    "life_expectancy_plot",
    "annuity_distribution_plot",
    "longevity_dashboard",
]


# --------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------


def simulate_mortality(
    ages=range(50, 101),
    years=range(1971, 2021),
    gompertz_a: float = 3.0e-5,
    gompertz_b: float = 0.095,
    drift: float = -0.8,
    sigma: float = 0.6,
    exposure: float = 1.0e5,
    b=None,
    seed=None,
) -> dict:
    """Simulate a Lee-Carter population with Poisson deaths.

    ``a_x = log(gompertz_a) + gompertz_b * x`` (Gompertz average rates),
    ``b_x`` defaults to a profile declining linearly with age (faster
    improvement at younger ages) normalised to sum to 1, and ``k_t`` is a
    random walk with drift centred to sum to zero.  Deaths are drawn from
    ``Poisson(E * m)``.  Returns a dict with ``deaths``, ``exposure`` and
    ``rates`` DataFrames (ages x years) plus the true ``a``, ``b`` and ``k``
    as Series.
    """
    rng = np.random.default_rng(seed)
    ages = np.asarray(list(ages), dtype=int)
    years = np.asarray(list(years), dtype=int)
    if ages.size < 2 or years.size < 3:
        raise ValueError("need at least 2 ages and 3 years")
    a = np.log(gompertz_a) + gompertz_b * ages
    if b is None:
        b = np.linspace(1.5, 0.5, ages.size)
    b = np.asarray(b, dtype=float)
    if b.shape != ages.shape:
        raise ValueError("b must have one value per age")
    b = b / b.sum()
    steps = drift + sigma * rng.standard_normal(years.size - 1)
    k = np.concatenate([[0.0], np.cumsum(steps)])
    k = k - k.mean()
    m = np.exp(a[:, None] + b[:, None] * k[None, :])
    expo = np.full(m.shape, float(exposure))
    deaths = rng.poisson(expo * m).astype(float)
    idx = pd.Index(ages, name="age")
    cols = pd.Index(years, name="year")
    return {
        "deaths": pd.DataFrame(deaths, idx, cols),
        "exposure": pd.DataFrame(expo, idx, cols),
        "rates": pd.DataFrame(m, idx, cols),
        "a": pd.Series(a, idx, name="a"),
        "b": pd.Series(b, idx, name="b"),
        "k": pd.Series(k, cols, name="k"),
    }


def mortality_from_long(
    df: pd.DataFrame,
    age: str = "age",
    year: str = "year",
    deaths: str = "deaths",
    exposure: str = "exposure",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pivot a long table into ``(deaths, exposure)`` age x year DataFrames.

    Duplicate (age, year) rows are summed.
    """
    for col in (age, year, deaths, exposure):
        if col not in df.columns:
            raise KeyError(f"column {col!r} not found")
    d = df.pivot_table(index=age, columns=year, values=deaths, aggfunc="sum")
    e = df.pivot_table(index=age, columns=year, values=exposure, aggfunc="sum")
    d = d.sort_index().sort_index(axis=1)
    e = e.reindex_like(d)
    d.index.name, d.columns.name = "age", "year"
    e.index.name, e.columns.name = "age", "year"
    return d, e


def _check_table(tab: pd.DataFrame, name: str) -> np.ndarray:
    if not isinstance(tab, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame (ages x years)")
    arr = tab.to_numpy(dtype=float)
    if arr.shape[0] < 2 or arr.shape[1] < 3:
        raise ValueError(f"{name} needs at least 2 ages and 3 years")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains missing or non-finite values")
    return arr


# --------------------------------------------------------------------------
# Lee-Carter fit
# --------------------------------------------------------------------------


@dataclass
class LeeCarter:
    """A fitted Lee-Carter model (see :func:`lee_carter`)."""

    ages: np.ndarray
    years: np.ndarray
    a: np.ndarray
    b: np.ndarray
    k: np.ndarray
    log_rates: np.ndarray  # observed log m
    explained: float
    deaths: np.ndarray | None = None
    exposure: np.ndarray | None = None
    reestimated: bool = False
    drift: float = field(init=False)
    sigma: float = field(init=False)

    def __post_init__(self):
        dk = np.diff(self.k)
        self.drift = float((self.k[-1] - self.k[0]) / (self.k.size - 1))
        dof = dk.size - 1
        self.sigma = float(np.sqrt(np.sum((dk - self.drift) ** 2) / dof))

    # -- fitted values ------------------------------------------------------
    @property
    def fitted_log_rates(self) -> np.ndarray:
        return self.a[:, None] + self.b[:, None] * self.k[None, :]

    @property
    def fitted_rates(self) -> pd.DataFrame:
        return pd.DataFrame(np.exp(self.fitted_log_rates), self._idx, self._cols)

    @property
    def observed_rates(self) -> pd.DataFrame:
        return pd.DataFrame(np.exp(self.log_rates), self._idx, self._cols)

    @property
    def _idx(self):
        return pd.Index(self.ages, name="age")

    @property
    def _cols(self):
        return pd.Index(self.years, name="year")

    @property
    def params(self) -> pd.DataFrame:
        """``a_x`` and ``b_x`` by age."""
        return pd.DataFrame({"a": self.a, "b": self.b}, index=self._idx)

    @property
    def kappa(self) -> pd.Series:
        return pd.Series(self.k, index=self._cols, name="k")

    def residuals(self) -> pd.DataFrame:
        """Poisson deviance residuals (log-rate residuals without deaths)."""
        if self.deaths is None:
            r = self.log_rates - self.fitted_log_rates
        else:
            d = self.deaths
            dhat = self.exposure * np.exp(self.fitted_log_rates)
            with np.errstate(divide="ignore", invalid="ignore"):
                term = np.where(d > 0, d * np.log(d / dhat), 0.0)
            dev = 2.0 * (term - (d - dhat))
            r = np.sign(d - dhat) * np.sqrt(np.maximum(dev, 0.0))
        return pd.DataFrame(r, self._idx, self._cols)

    def summary(self) -> dict:
        """Headline numbers: fit quality and the kappa random walk."""
        T = self.k.size
        return {
            "ages": f"{self.ages[0]}-{self.ages[-1]}",
            "years": f"{self.years[0]}-{self.years[-1]}",
            "explained_variance": self.explained,
            "reestimated": self.reestimated,
            "drift": self.drift,
            "drift_se": self.sigma / np.sqrt(T - 1),
            "sigma": self.sigma,
            "annual_improvement_avg": float(-np.mean(self.b) * self.drift),
            "rmse_log_rate": float(
                np.sqrt(np.mean((self.log_rates - self.fitted_log_rates) ** 2))
            ),
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            "| quantity | value |",
            "|---|---|",
            f"| ages / years | {s['ages']} / {s['years']} |",
            f"| variance explained by b·k | {s['explained_variance']:.1%} |",
            f"| kappa drift (SE) | {s['drift']:.3f} ({s['drift_se']:.3f}) |",
            f"| kappa sigma | {s['sigma']:.3f} |",
            f"| avg annual rate improvement | {s['annual_improvement_avg']:.2%} |",
            f"| RMSE log m | {s['rmse_log_rate']:.4f} |",
        ]
        return "\n".join(lines)


def _reestimate_k(a, b, k0, deaths, exposure):
    k = k0.copy()
    for t in range(k.size):
        target = deaths[:, t].sum()
        if target <= 0:
            raise ValueError("a year with zero total deaths cannot be re-estimated")
        e = exposure[:, t]

        def f(kk, e=e, target=target):
            return np.sum(e * np.exp(a + b * kk)) - target

        lo, hi = k[t] - 1.0, k[t] + 1.0
        width = 1.0
        for _ in range(60):
            if f(lo) * f(hi) < 0:
                break
            width *= 2.0
            lo, hi = k[t] - width, k[t] + width
        else:  # pragma: no cover - pathological b profiles
            raise RuntimeError("could not bracket the re-estimated kappa")
        k[t] = optimize.brentq(f, lo, hi, xtol=1e-12)
    return k


def lee_carter(
    rates: pd.DataFrame | None = None,
    *,
    deaths: pd.DataFrame | None = None,
    exposure: pd.DataFrame | None = None,
    reestimate: bool = True,
) -> LeeCarter:
    """Fit the Lee-Carter model by SVD (optionally re-estimating ``k_t``).

    Pass either ``rates`` (central death rates) or both ``deaths`` and
    ``exposure``.  With deaths, ``reestimate=True`` refits each ``k_t`` so
    fitted deaths equal observed deaths in that year (Lee & Carter 1992).
    """
    d_arr = e_arr = None
    if rates is None:
        if deaths is None or exposure is None:
            raise ValueError("pass rates, or both deaths and exposure")
        d_arr = _check_table(deaths, "deaths")
        e_arr = _check_table(exposure.reindex_like(deaths), "exposure")
        if np.any(e_arr <= 0):
            raise ValueError("exposure must be positive")
        if np.any(d_arr < 0):
            raise ValueError("deaths must be non-negative")
        if np.any(d_arr == 0):
            raise ValueError(
                "zero deaths give log(0); group ages or years before fitting"
            )
        m = d_arr / e_arr
        tab = deaths
    else:
        if deaths is not None or exposure is not None:
            raise ValueError("pass rates or deaths/exposure, not both")
        m = _check_table(rates, "rates")
        tab = rates
        if np.any(m <= 0):
            raise ValueError("rates must be positive")
    ages = np.asarray(tab.index)
    years = np.asarray(tab.columns)
    logm = np.log(m)
    a = logm.mean(axis=1)
    z = logm - a[:, None]
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    b = u[:, 0].copy()
    k = s[0] * vt[0].copy()
    scale = b.sum()
    if abs(scale) < 1e-12:
        raise ValueError("first age profile sums to zero; cannot normalise b")
    b, k = b / scale, k * scale
    explained = float(s[0] ** 2 / np.sum(s**2)) if np.sum(s**2) > 0 else 1.0
    did = False
    if d_arr is not None and reestimate:
        k = _reestimate_k(a, b, k, d_arr, e_arr)
        shift = k.mean()
        a, k = a + b * shift, k - shift
        did = True
    return LeeCarter(
        ages=ages,
        years=years,
        a=a,
        b=b,
        k=k,
        log_rates=logm,
        explained=explained,
        deaths=d_arr,
        exposure=e_arr,
        reestimated=did,
    )


# --------------------------------------------------------------------------
# Forecasting
# --------------------------------------------------------------------------


def _future_years(lc: LeeCarter, horizon: int) -> np.ndarray:
    return np.asarray(lc.years[-1]) + np.arange(1, horizon + 1)


def forecast_kappa(
    lc: LeeCarter, horizon: int = 30, level: float = 0.95
) -> pd.DataFrame:
    """Analytic random-walk-with-drift forecast of ``k_t`` with intervals.

    The standard error includes drift estimation error:
    ``sqrt(h sigma^2 + h^2 sigma^2 / (T - 1))``.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    T = lc.k.size
    h = np.arange(1, horizon + 1)
    mean = lc.k[-1] + h * lc.drift
    se = lc.sigma * np.sqrt(h + h**2 / (T - 1))
    z = stats.norm.ppf(0.5 + level / 2)
    return pd.DataFrame(
        {"mean": mean, "se": se, "lower": mean - z * se, "upper": mean + z * se},
        index=pd.Index(_future_years(lc, horizon), name="year"),
    )


def simulate_kappa(
    lc: LeeCarter,
    horizon: int = 30,
    n_sims: int = 5000,
    parameter_uncertainty: bool = True,
    seed=None,
) -> np.ndarray:
    """Simulated ``k`` paths, shape ``(n_sims, horizon)``.

    With ``parameter_uncertainty`` each path first draws its own volatility
    (scaled inverse chi-square) and drift (normal around the estimate).
    """
    if horizon < 1 or n_sims < 1:
        raise ValueError("horizon and n_sims must be >= 1")
    rng = np.random.default_rng(seed)
    T = lc.k.size
    if parameter_uncertainty:
        dof = T - 2
        sig2 = lc.sigma**2 * dof / rng.chisquare(dof, size=n_sims)
        theta = lc.drift + np.sqrt(sig2 / (T - 1)) * rng.standard_normal(n_sims)
        sig = np.sqrt(sig2)
    else:
        theta = np.full(n_sims, lc.drift)
        sig = np.full(n_sims, lc.sigma)
    eps = rng.standard_normal((n_sims, horizon))
    steps = theta[:, None] + sig[:, None] * eps
    return lc.k[-1] + np.cumsum(steps, axis=1)


def projected_rates(lc: LeeCarter, k_path) -> pd.DataFrame:
    """Central death rates (ages x future years) for one ``k`` path."""
    k_path = np.asarray(k_path, dtype=float).ravel()
    m = np.exp(lc.a[:, None] + lc.b[:, None] * k_path[None, :])
    return pd.DataFrame(
        m,
        index=pd.Index(lc.ages, name="age"),
        columns=pd.Index(_future_years(lc, k_path.size), name="year"),
    )


# --------------------------------------------------------------------------
# Life tables and annuities
# --------------------------------------------------------------------------


def _as_2d(m) -> tuple[np.ndarray, bool]:
    arr = np.asarray(m, dtype=float)
    one = arr.ndim == 1
    arr = np.atleast_2d(arr)
    if arr.shape[1] < 1:
        raise ValueError("need at least one rate")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError("rates must be positive and finite")
    return arr, one


def _survivors(m: np.ndarray) -> np.ndarray:
    """``l_t`` at the start of each age interval (l_0 = 1)."""
    cum = np.cumsum(m, axis=1)
    surv = np.ones_like(m)
    surv[:, 1:] = np.exp(-cum[:, :-1])
    return surv


def life_expectancy(m) -> float | np.ndarray:
    """Life expectancy from a sequence of central rates (last age open).

    ``m`` may be 1-D (one life) or 2-D (one row per scenario).
    """
    arr, one = _as_2d(m)
    surv = _survivors(arr)
    p = np.exp(-arr)
    big_l = surv * (1.0 - p) / arr
    big_l[:, -1] = surv[:, -1] / arr[:, -1]
    e = big_l.sum(axis=1)
    return float(e[0]) if one else e


def annuity_value(m, rate: float = 0.03) -> float | np.ndarray:
    """Whole-life annuity of 1 a year in arrears for the given rates.

    ``m`` holds the rates the annuitant faces at successive ages (1-D or one
    row per scenario); the last rate continues forever (geometric tail).
    """
    if rate <= -1:
        raise ValueError("rate must be > -1")
    arr, one = _as_2d(m)
    v = 1.0 / (1.0 + rate)
    n = arr.shape[1]
    surv = _survivors(arr)
    p_last = np.exp(-arr[:, -1])
    if n == 1:
        val = v * p_last / (1.0 - v * p_last)
    else:
        t = np.arange(n)
        disc = v**t
        val = (disc[1 : n - 1] * surv[:, 1 : n - 1]).sum(axis=1)
        val = val + disc[n - 1] * surv[:, n - 1] / (1.0 - v * p_last)
    return float(val[0]) if one else val


def _age_pos(lc: LeeCarter, age: int) -> int:
    ages = np.asarray(lc.ages)
    if not np.all(np.diff(ages) == 1):
        raise ValueError("ages must be consecutive integers for life-table work")
    hits = np.nonzero(ages == age)[0]
    if hits.size == 0:
        raise ValueError(f"age {age} outside fitted range {ages[0]}-{ages[-1]}")
    return int(hits[0])


def period_life_expectancy(
    lc: LeeCarter, age: int | None = None, fitted: bool = True
) -> pd.Series:
    """Period life expectancy at ``age`` (default lowest age) by year."""
    pos = _age_pos(lc, lc.ages[0] if age is None else age)
    logm = lc.fitted_log_rates if fitted else lc.log_rates
    e = life_expectancy(np.exp(logm[pos:, :]).T)
    return pd.Series(e, index=pd.Index(lc.years, name="year"), name="e_x")


def life_expectancy_forecast(
    lc: LeeCarter,
    age: int | None = None,
    horizon: int = 30,
    n_sims: int = 2000,
    level: float = 0.95,
    parameter_uncertainty: bool = True,
    seed=None,
) -> pd.DataFrame:
    """Simulated period life expectancy at ``age`` for each future year."""
    pos = _age_pos(lc, lc.ages[0] if age is None else age)
    paths = simulate_kappa(lc, horizon, n_sims, parameter_uncertainty, seed)
    central = lc.k[-1] + lc.drift * np.arange(1, horizon + 1)
    a, b = lc.a[pos:], lc.b[pos:]
    out = np.empty((n_sims, horizon))
    for h in range(horizon):
        m = np.exp(a[None, :] + b[None, :] * paths[:, h : h + 1])
        out[:, h] = life_expectancy(m)
    cen = life_expectancy(np.exp(a[None, :] + b[None, :] * central[:, None]))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return pd.DataFrame(
        {
            "central": cen,
            "mean": out.mean(axis=0),
            "lower": np.quantile(out, lo, axis=0),
            "upper": np.quantile(out, hi, axis=0),
        },
        index=pd.Index(_future_years(lc, horizon), name="year"),
    )


def cohort_rates(lc: LeeCarter, age: int, k_paths) -> np.ndarray:
    """Rates along the cohort diagonal from ``age`` in the first forecast year.

    ``k_paths`` is 1-D (one path) or ``(n_sims, horizon)`` with ``horizon`` at
    least the number of ages from ``age`` to the top age.  Returns an array
    ``(n_sims, n_ages)`` (1-D for a 1-D path).
    """
    pos = _age_pos(lc, age)
    paths = np.asarray(k_paths, dtype=float)
    one = paths.ndim == 1
    paths = np.atleast_2d(paths)
    n = lc.ages.size - pos
    if paths.shape[1] < n:
        raise ValueError(f"k paths need at least {n} years for age {age}")
    m = np.exp(lc.a[None, pos:] + lc.b[None, pos:] * paths[:, :n])
    return m[0] if one else m


def _central_path(lc: LeeCarter, n: int) -> np.ndarray:
    return lc.k[-1] + lc.drift * np.arange(1, n + 1)


def cohort_life_expectancy(lc: LeeCarter, age: int) -> float:
    """Cohort life expectancy at ``age`` on the central (drift) projection."""
    n = lc.ages.size - _age_pos(lc, age)
    return life_expectancy(cohort_rates(lc, age, _central_path(lc, n)))


@dataclass
class AnnuityResult:
    """Simulated annuity values (see :func:`annuity_distribution`)."""

    age: int
    rate: float
    values: np.ndarray
    best_estimate: float
    shocked: float
    shock: float

    @property
    def mean(self) -> float:
        return float(self.values.mean())

    @property
    def sd(self) -> float:
        return float(self.values.std(ddof=1))

    def quantile(self, q: float) -> float:
        return float(np.quantile(self.values, q))

    @property
    def var_capital(self) -> float:
        """Run-off 99.5% quantile minus the best estimate."""
        return self.quantile(0.995) - self.best_estimate

    @property
    def shock_capital(self) -> float:
        return self.shocked - self.best_estimate

    def summary(self) -> pd.Series:
        be = self.best_estimate
        return pd.Series(
            {
                "best_estimate": be,
                "mean": self.mean,
                "sd": self.sd,
                "q75": self.quantile(0.75),
                "q95": self.quantile(0.95),
                "q995": self.quantile(0.995),
                "var_capital": self.var_capital,
                "var_capital_pct": self.var_capital / be,
                "shocked": self.shocked,
                "shock_capital": self.shock_capital,
                "shock_capital_pct": self.shock_capital / be,
                "shock_quantile": float(np.mean(self.values <= self.shocked)),
            },
            name=f"annuity age {self.age} @ {self.rate:.2%}",
        )


def longevity_shock(
    lc: LeeCarter, age: int = 65, rate: float = 0.03, shock: float = 0.20
) -> dict:
    """Best-estimate vs shocked annuity and life expectancy at ``age``.

    The shock is a permanent proportional fall in every future mortality rate
    on the central projection (Solvency II longevity stress uses 20%).
    """
    if not 0 <= shock < 1:
        raise ValueError("shock must be in [0, 1)")
    n = lc.ages.size - _age_pos(lc, age)
    m = cohort_rates(lc, age, _central_path(lc, n))
    be = annuity_value(m, rate)
    sh = annuity_value(m * (1 - shock), rate)
    return {
        "best_estimate": be,
        "shocked": sh,
        "capital": sh - be,
        "capital_pct": (sh - be) / be,
        "life_expectancy": life_expectancy(m),
        "life_expectancy_shocked": life_expectancy(m * (1 - shock)),
    }


def annuity_distribution(
    lc: LeeCarter,
    age: int = 65,
    rate: float = 0.03,
    n_sims: int = 5000,
    parameter_uncertainty: bool = True,
    shock: float = 0.20,
    seed=None,
) -> AnnuityResult:
    """Distribution of the cohort annuity value under simulated ``k`` paths."""
    n = lc.ages.size - _age_pos(lc, age)
    paths = simulate_kappa(lc, n, n_sims, parameter_uncertainty, seed)
    values = annuity_value(cohort_rates(lc, age, paths), rate)
    sh = longevity_shock(lc, age, rate, shock)
    return AnnuityResult(
        age=age,
        rate=rate,
        values=np.atleast_1d(values),
        best_estimate=sh["best_estimate"],
        shocked=sh["shocked"],
        shock=shock,
    )


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------


def backtest(
    rates: pd.DataFrame | None = None,
    *,
    deaths: pd.DataFrame | None = None,
    exposure: pd.DataFrame | None = None,
    holdout: int = 10,
    age: int | None = None,
    level: float = 0.95,
    n_sims: int = 2000,
    seed=None,
) -> pd.DataFrame:
    """Fit on all but the last ``holdout`` years and score the forecast.

    For each holdout year: RMSE of log rates for the Lee-Carter central
    forecast and for a naive "last observed year's rates" benchmark, and the
    observed period life expectancy at ``age`` vs the simulated interval
    (which covers only trend risk, not Poisson noise in small populations).
    """
    tab = rates if rates is not None else deaths
    if tab is None:
        raise ValueError("pass rates, or both deaths and exposure")
    if not 1 <= holdout <= tab.shape[1] - 3:
        raise ValueError("holdout must leave at least 3 fitting years")
    fit_cols = tab.columns[:-holdout]
    test_cols = tab.columns[-holdout:]
    if rates is not None:
        lc = lee_carter(rates[fit_cols])
        obs = np.log(rates[test_cols].to_numpy(dtype=float))
    else:
        if exposure is None:
            raise ValueError("pass rates, or both deaths and exposure")
        lc = lee_carter(deaths=deaths[fit_cols], exposure=exposure[fit_cols])
        obs = np.log(
            deaths[test_cols].to_numpy(dtype=float)
            / exposure.reindex_like(deaths)[test_cols].to_numpy(dtype=float)
        )
    central = _central_path(lc, holdout)
    pred = lc.a[:, None] + lc.b[:, None] * central[None, :]
    naive = lc.log_rates[:, -1:]
    pos = _age_pos(lc, lc.ages[0] if age is None else age)
    ef = life_expectancy_forecast(
        lc, lc.ages[pos], holdout, n_sims=n_sims, level=level, seed=seed
    )
    e_obs = life_expectancy(np.exp(obs[pos:, :]).T)
    out = pd.DataFrame(
        {
            "horizon": np.arange(1, holdout + 1),
            "rmse_lee_carter": np.sqrt(np.mean((obs - pred) ** 2, axis=0)),
            "rmse_naive": np.sqrt(np.mean((obs - naive) ** 2, axis=0)),
            "e_observed": e_obs,
            "e_forecast": ef["central"].to_numpy(),
            "e_lower": ef["lower"].to_numpy(),
            "e_upper": ef["upper"].to_numpy(),
        },
        index=pd.Index(np.asarray(test_cols), name="year"),
    )
    out["e_inside"] = (out["e_observed"] >= out["e_lower"]) & (
        out["e_observed"] <= out["e_upper"]
    )
    return out


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def _ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def parameter_plot(lc: LeeCarter, axes=None):
    """Three panels: ``a_x``, ``b_x`` by age and ``k_t`` by year."""
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    else:
        fig = np.ravel(axes)[0].figure
    axes = np.ravel(axes)
    axes[0].plot(lc.ages, lc.a, color="#1f4e79")
    axes[0].set(title="a_x: average log mortality", xlabel="age", ylabel="log m")
    axes[1].plot(lc.ages, lc.b, color="#c0504d")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(title="b_x: sensitivity to k", xlabel="age")
    axes[2].plot(lc.years, lc.k, color="#4f6228", marker=".")
    axes[2].set(title=f"k_t (drift {lc.drift:.2f}/yr)", xlabel="year")
    fig.tight_layout()
    return fig, axes


def kappa_fan_plot(
    lc: LeeCarter,
    horizon: int = 30,
    n_sims: int = 2000,
    levels=(0.5, 0.8, 0.95),
    parameter_uncertainty: bool = True,
    seed=None,
    ax=None,
):
    """History of ``k_t`` with a simulated forecast fan and analytic bounds."""
    fig, ax = _ax(ax)
    paths = simulate_kappa(lc, horizon, n_sims, parameter_uncertainty, seed)
    fut = _future_years(lc, horizon)
    ax.plot(lc.years, lc.k, color="black", lw=1.5, label="estimated k")
    for i, lev in enumerate(sorted(levels, reverse=True)):
        lo = np.quantile(paths, (1 - lev) / 2, axis=0)
        hi = np.quantile(paths, 1 - (1 - lev) / 2, axis=0)
        ax.fill_between(
            fut, lo, hi, color="#1f4e79", alpha=0.2 + 0.15 * i, label=f"{lev:.0%}"
        )
    fc = forecast_kappa(lc, horizon, max(levels))
    ax.plot(fut, fc["mean"], color="#1f4e79", lw=1.5, label="drift forecast")
    ax.plot(fut, fc["lower"], color="#c0504d", ls="--", lw=1, label="analytic")
    ax.plot(fut, fc["upper"], color="#c0504d", ls="--", lw=1)
    ax.set(title="Mortality index k_t forecast", xlabel="year", ylabel="k")
    ax.legend(fontsize=8)
    return fig, ax


def residual_heatmap(lc: LeeCarter, ax=None, cmap: str = "RdBu_r"):
    """Age x year residual heatmap; diagonal stripes signal cohort effects."""
    fig, ax = _ax(ax, (9, 5))
    r = lc.residuals().to_numpy()
    lim = float(np.nanmax(np.abs(r))) or 1.0
    im = ax.imshow(
        r,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=-lim,
        vmax=lim,
        extent=[
            lc.years[0] - 0.5,
            lc.years[-1] + 0.5,
            lc.ages[0] - 0.5,
            lc.ages[-1] + 0.5,
        ],
    )
    kind = "deviance" if lc.deaths is not None else "log-rate"
    ax.set(title=f"Lee-Carter {kind} residuals", xlabel="year", ylabel="age")
    fig.colorbar(im, ax=ax, shrink=0.85)
    return fig, ax


def life_expectancy_plot(
    lc: LeeCarter,
    age: int | None = None,
    horizon: int = 30,
    n_sims: int = 2000,
    level: float = 0.95,
    seed=None,
    ax=None,
):
    """Observed and fitted period life expectancy with a forecast band."""
    fig, ax = _ax(ax)
    age = lc.ages[0] if age is None else age
    obs = period_life_expectancy(lc, age, fitted=False)
    fit = period_life_expectancy(lc, age, fitted=True)
    fc = life_expectancy_forecast(lc, age, horizon, n_sims, level, seed=seed)
    ax.plot(obs.index, obs.values, ".", color="grey", label="observed")
    ax.plot(fit.index, fit.values, color="black", lw=1.2, label="fitted")
    ax.fill_between(
        fc.index,
        fc["lower"],
        fc["upper"],
        color="#1f4e79",
        alpha=0.25,
        label=f"{level:.0%} interval",
    )
    ax.plot(fc.index, fc["central"], color="#1f4e79", lw=1.5, label="central")
    ax.set(title=f"Period life expectancy at {age}", xlabel="year", ylabel="years")
    ax.legend(fontsize=8)
    return fig, ax


def annuity_distribution_plot(result: AnnuityResult, ax=None, bins: int = 50):
    """Histogram of simulated annuity values with BE, 99.5% and shock lines."""
    fig, ax = _ax(ax)
    ax.hist(result.values, bins=bins, color="#9bbb59", alpha=0.8)
    be, q = result.best_estimate, result.quantile(0.995)
    ax.axvline(be, color="black", lw=1.5, label=f"best estimate {be:.3f}")
    ax.axvline(q, color="#c0504d", ls="--", label=f"99.5% {q:.3f}")
    ax.axvline(
        result.shocked,
        color="#1f4e79",
        ls=":",
        lw=2,
        label=f"{result.shock:.0%} shock {result.shocked:.3f}",
    )
    ax.set(
        title=f"Annuity value at age {result.age} ({result.rate:.1%})",
        xlabel="present value of 1 p.a.",
        ylabel="simulations",
    )
    ax.legend(fontsize=8)
    return fig, ax


def longevity_dashboard(
    lc: LeeCarter,
    age: int = 65,
    rate: float = 0.03,
    horizon: int = 30,
    n_sims: int = 2000,
    seed=0,
):
    """2x2 dashboard: k fan, residuals, life expectancy, annuity distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    kappa_fan_plot(lc, horizon, n_sims, seed=seed, ax=axes[0, 0])
    residual_heatmap(lc, ax=axes[0, 1])
    life_expectancy_plot(lc, age, horizon, n_sims, seed=seed, ax=axes[1, 0])
    res = annuity_distribution(lc, age, rate, n_sims, seed=seed)
    annuity_distribution_plot(res, ax=axes[1, 1])
    fig.tight_layout()
    return fig, axes
