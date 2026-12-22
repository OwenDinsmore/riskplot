"""GARCH volatility models: fit, forecast and diagnose conditional volatility.

This module fits GARCH(1,1) and GJR-GARCH(1,1) (Glosten-Jagannathan-Runkle,
the "leverage" variant where negative shocks raise variance more than
positive ones) to a single return series by maximum likelihood, with normal
or standardised Student-t innovations, and draws the charts a risk desk
uses to read the fit:

* :func:`fit_garch` -> :class:`GarchResult` -- parameters with robust
  (Bollerslev-Wooldridge sandwich) standard errors, conditional volatility,
  standardised residuals, persistence, half-life and long-run volatility.
* :meth:`GarchResult.forecast_variance` / :meth:`GarchResult.term_structure`
  -- closed-form multi-step variance forecasts and the implied volatility
  term structure (annualised average volatility over the next ``h``
  periods), from the end of the sample or from any in-sample date.
* :meth:`GarchResult.news_impact` -- the news-impact curve (next-period
  variance as a function of today's shock, Engle & Ng 1993).
* :meth:`GarchResult.value_at_risk` -- one-step-ahead VaR and expected
  shortfall under the fitted innovation distribution.
* :meth:`GarchResult.diagnostics` -- Ljung-Box on standardised and squared
  standardised residuals (did the model absorb the volatility clustering?),
  Engle's ARCH-LM, the Engle-Ng joint sign-bias test (is an asymmetric model
  needed?), Jarque-Bera and a KS test against the fitted distribution.
* :func:`compare_garch_models` -- fit every model x distribution and rank by
  BIC alongside the residual diagnostics.
* Plots: :func:`plot_conditional_volatility`,
  :func:`plot_volatility_term_structure`, :func:`plot_news_impact`,
  :func:`plot_standardized_residuals` and :func:`garch_dashboard`.

Model (``eps_t = r_t - mu``, ``I_t = 1`` if ``eps_t < 0``)::

    sigma2_t = omega + (alpha + gamma * I_{t-1}) * eps_{t-1}**2 + beta * sigma2_{t-1}

``gamma = 0`` for plain GARCH.  Persistence is ``alpha + beta + kappa *
gamma`` with ``kappa = P(z < 0) = 1/2`` for the (symmetric) innovation
distributions used here; stationarity (persistence < 1), ``omega > 0``,
``alpha, beta >= 0`` and ``alpha + gamma >= 0`` are imposed as constraints.
The recursion is started at the sample mean of ``eps**2`` (backcast).

Notes
-----
* Plots format volatilities as percentages, so pass returns as decimals
  (0.01 = 1%) when plotting; the fit itself is unit-free.
* Returns are rescaled internally to unit variance before optimisation and
  all reported quantities are mapped back to the original units, so inputs
  in decimals or in percent give equivalent fits.
* Parameters that finish on a bound (for example ``alpha = 0``) are held
  fixed when computing the Hessian; their standard errors are ``NaN`` and
  they are listed in :attr:`GarchResult.at_bound`.
* Forecasts from in-sample origins use the full-sample parameters, so they
  are *not* a point-in-time backtest (the parameters saw the whole sample).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy import optimize, signal, special, stats

__all__ = [
    "GarchResult",
    "GarchComparison",
    "fit_garch",
    "compare_garch_models",
    "simulate_garch",
    "plot_conditional_volatility",
    "plot_volatility_term_structure",
    "plot_news_impact",
    "plot_standardized_residuals",
    "garch_dashboard",
]

_MODELS = ("garch", "gjr")
_DISTS = ("normal", "t")
_MEANS = ("constant", "zero")
_MIN_OBS = 100
_KAPPA = 0.5  # P(z < 0) for symmetric innovations

ArrayLike = Sequence[float] | np.ndarray | pd.Series | pd.DataFrame


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _as_series(returns: ArrayLike) -> pd.Series:
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError(
                "returns must be one series; got a DataFrame with "
                f"{returns.shape[1]} columns"
            )
        returns = returns.iloc[:, 0]
    if isinstance(returns, pd.Series):
        s = returns.astype(float)
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"returns must be 1-D; got shape {arr.shape}")
        s = pd.Series(arr)
    n_nan = int(s.isna().sum())
    if n_nan:
        warnings.warn(
            f"dropping {n_nan} missing return(s) before fitting", stacklevel=3
        )
        s = s.dropna()
    if not np.all(np.isfinite(s.to_numpy())):
        raise ValueError("returns contain infinite values")
    if len(s) < _MIN_OBS:
        raise ValueError(
            f"need at least {_MIN_OBS} returns to fit a GARCH model; got {len(s)}"
        )
    if float(s.std()) == 0.0:
        raise ValueError("returns are constant; volatility is not identified")
    return s


def _check_choice(name: str, value: str, options: Sequence[str]) -> str:
    v = str(value).lower()
    if v not in options:
        raise ValueError(f"{name} must be one of {list(options)}; got {value!r}")
    return v


# ---------------------------------------------------------------------------
# Likelihood machinery (operates on unit-variance scaled returns)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Spec:
    model: str
    dist: str
    mean: str

    @property
    def names(self) -> List[str]:
        names = []
        if self.mean == "constant":
            names.append("mu")
        names += ["omega", "alpha"]
        if self.model == "gjr":
            names.append("gamma")
        names.append("beta")
        if self.dist == "t":
            names.append("nu")
        return names

    def unpack(self, theta: np.ndarray) -> Dict[str, float]:
        p = dict(zip(self.names, (float(x) for x in theta)))
        p.setdefault("mu", 0.0)
        p.setdefault("gamma", 0.0)
        p.setdefault("nu", np.inf)
        return p

    def bounds(self) -> List[Tuple[float, float]]:
        table = {
            "mu": (-5.0, 5.0),
            "omega": (1e-8, 10.0),
            "alpha": (0.0, 1.0),
            "gamma": (-1.0, 2.0),
            "beta": (0.0, 1.0),
            "nu": (2.05, 500.0),
        }
        return [table[n] for n in self.names]


def _variance_path(
    eps: np.ndarray, omega: float, alpha: float, gamma: float, beta: float
) -> np.ndarray:
    """sigma2_t for t = 0..n-1 (and the one-step forecast at index n)."""
    n = len(eps)
    backcast = float(np.mean(eps**2))
    shock = (alpha + gamma * (eps < 0)) * eps**2
    u = omega + shock  # u[t] drives sigma2[t + 1]
    out = np.empty(n + 1)
    out[0] = backcast
    tail, _ = signal.lfilter([1.0], [1.0, -beta], u, zi=[beta * backcast])
    out[1:] = tail
    return out


def _loglik_obs(theta: np.ndarray, r: np.ndarray, spec: _Spec) -> np.ndarray:
    p = spec.unpack(theta)
    eps = r - p["mu"]
    s2 = _variance_path(eps, p["omega"], p["alpha"], p["gamma"], p["beta"])[:-1]
    if np.any(~np.isfinite(s2)) or np.any(s2 <= 0):
        return np.full(len(r), -np.inf)
    if spec.dist == "normal":
        return -0.5 * (np.log(2 * np.pi) + np.log(s2) + eps**2 / s2)
    nu = p["nu"]
    const = (
        special.gammaln((nu + 1) / 2)
        - special.gammaln(nu / 2)
        - 0.5 * np.log(np.pi * (nu - 2))
    )
    return const - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(eps**2 / ((nu - 2) * s2))


def _starts(spec: _Spec, r: np.ndarray) -> List[np.ndarray]:
    starts = []
    for a, b in ((0.05, 0.90), (0.10, 0.80), (0.03, 0.95), (0.20, 0.60)):
        p = {"mu": float(np.mean(r)), "alpha": a, "beta": b, "nu": 8.0}
        if spec.model == "gjr":
            p["alpha"] = a / 2
            p["gamma"] = a
        pers = p["alpha"] + p["beta"] + _KAPPA * p.get("gamma", 0.0)
        p["omega"] = max(1e-4, (1 - pers) * float(np.var(r)))
        starts.append(np.array([p[n] for n in spec.names]))
    return starts


def _optimise(r: np.ndarray, spec: _Spec, fix_dynamics: bool = False):
    names = spec.names
    bounds = spec.bounds()
    if fix_dynamics:  # constant variance: alpha = gamma = beta = 0
        for nme in ("alpha", "gamma", "beta"):
            if nme in names:
                bounds[names.index(nme)] = (0.0, 0.0)
    ia, ib = names.index("alpha"), names.index("beta")
    ig = names.index("gamma") if "gamma" in names else None

    def objective(theta):
        ll = _loglik_obs(theta, r, spec)
        val = -float(np.mean(ll))
        return val if np.isfinite(val) else 1e10

    def stationarity(theta):
        g = theta[ig] if ig is not None else 0.0
        return 1.0 - 1e-6 - (theta[ia] + theta[ib] + _KAPPA * g)

    cons = [{"type": "ineq", "fun": stationarity}]
    if ig is not None:
        cons.append({"type": "ineq", "fun": lambda th: th[ia] + th[ig]})

    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best = None
    for x0 in _starts(spec, r):
        x0 = np.clip(x0, lo, hi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(
                objective,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"maxiter": 500, "ftol": 1e-10},
            )
        if best is None or res.fun < best.fun:
            best = res
    return best


def _steps(theta: np.ndarray) -> np.ndarray:
    return 1e-4 * np.maximum(np.abs(theta), 1e-2)


def _scores(theta: np.ndarray, r: np.ndarray, spec: _Spec, free: List[int]):
    h = _steps(theta)
    g = np.zeros((len(r), len(free)))
    for j, i in enumerate(free):
        up, dn = theta.copy(), theta.copy()
        up[i] += h[i]
        dn[i] -= h[i]
        g[:, j] = (_loglik_obs(up, r, spec) - _loglik_obs(dn, r, spec)) / (2 * h[i])
    return g


def _hessian(theta: np.ndarray, r: np.ndarray, spec: _Spec, free: List[int]):
    h = _steps(theta)

    def f(t):
        return float(np.sum(_loglik_obs(t, r, spec)))

    k = len(free)
    H = np.zeros((k, k))
    for a, i in enumerate(free):
        for b, j in enumerate(free[a:], start=a):
            vals = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                t = theta.copy()
                t[i] += si * h[i]
                t[j] += sj * h[j]
                vals.append(f(t))
            H[a, b] = H[b, a] = (vals[0] - vals[1] - vals[2] + vals[3]) / (
                4 * h[i] * h[j]
            )
    return H


def _t_scale(nu: float) -> float:
    return float(np.sqrt((nu - 2) / nu))


def _z_ppf(q: float, nu: float) -> float:
    if not np.isfinite(nu):
        return float(stats.norm.ppf(q))
    return float(stats.t.ppf(q, nu)) * _t_scale(nu)


def _z_es(tail: float, nu: float) -> float:
    """Expected shortfall of the *loss* -z at tail probability ``tail``."""
    if not np.isfinite(nu):
        return float(stats.norm.pdf(stats.norm.ppf(tail)) / tail)
    q = stats.t.ppf(tail, nu)
    es = stats.t.pdf(q, nu) / tail * (nu + q**2) / (nu - 1)
    return float(es) * _t_scale(nu)


def _ljung_box(x: np.ndarray, lags: int, df: int) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    denom = float(np.dot(x, x))
    if denom == 0:
        return np.nan, np.nan
    acf = np.array([np.dot(x[k:], x[:-k]) / denom for k in range(1, lags + 1)])
    q = n * (n + 2) * float(np.sum(acf**2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, max(df, 1)))


def _acf(x: np.ndarray, lags: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    denom = float(np.dot(x, x))
    return np.array([np.dot(x[k:], x[:-k]) / denom for k in range(1, lags + 1)])


def _lm_regression(y: np.ndarray, X: np.ndarray) -> Tuple[float, int]:
    """n * R^2 from OLS of y on [1, X]."""
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum(resid**2)) / tss if tss > 0 else 0.0
    return len(y) * r2, X.shape[1]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class GarchResult:
    """A fitted GARCH / GJR-GARCH model.

    All quantities are in the units of the input returns (per period);
    ``annualised`` values multiply variances by :attr:`periods_per_year`.
    """

    model: str
    dist: str
    mean: str
    params: pd.Series
    std_errors: pd.Series
    std_errors_hessian: pd.Series
    loglik: float
    n_obs: int
    converged: bool
    message: str
    returns: pd.Series
    conditional_volatility: pd.Series
    periods_per_year: float
    at_bound: List[str] = field(default_factory=list)
    _next_variance: float = 0.0

    # -- scalar summaries --------------------------------------------------

    @property
    def n_params(self) -> int:
        return len(self.params)

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.n_params * np.log(self.n_obs) - 2 * self.loglik

    def _p(self, name: str, default: float = 0.0) -> float:
        return float(self.params[name]) if name in self.params else default

    @property
    def mu(self) -> float:
        return self._p("mu")

    @property
    def nu(self) -> float:
        return self._p("nu", np.inf)

    @property
    def persistence(self) -> float:
        """alpha + beta + gamma / 2: decay rate of a variance shock."""
        return self._p("alpha") + self._p("beta") + _KAPPA * self._p("gamma")

    @property
    def half_life(self) -> float:
        """Periods for a variance shock to decay by half (inf if integrated)."""
        p = self.persistence
        if p <= 0:
            return 0.0
        if p >= 1:
            return np.inf
        return float(np.log(0.5) / np.log(p))

    @property
    def unconditional_variance(self) -> float:
        p = self.persistence
        return self._p("omega") / (1 - p) if p < 1 else np.inf

    @property
    def unconditional_volatility(self) -> float:
        """Long-run volatility, annualised."""
        return float(np.sqrt(self.unconditional_variance * self.periods_per_year))

    @property
    def residuals(self) -> pd.Series:
        return (self.returns - self.mu).rename("residual")

    @property
    def std_residuals(self) -> pd.Series:
        return (self.residuals / self.conditional_volatility).rename("std_residual")

    @property
    def annualized_volatility(self) -> pd.Series:
        return (self.conditional_volatility * np.sqrt(self.periods_per_year)).rename(
            "annualized_volatility"
        )

    # -- tables --------------------------------------------------------------

    def summary(self) -> pd.DataFrame:
        """Parameter table: estimate, robust and Hessian SEs, t-stat, p-value."""
        se = self.std_errors
        t = self.params / se
        out = pd.DataFrame(
            {
                "estimate": self.params,
                "std_error": se,
                "std_error_hessian": self.std_errors_hessian,
                "t_stat": t,
                "p_value": 2 * stats.norm.sf(np.abs(t)),
                "at_bound": [n in self.at_bound for n in self.params.index],
            }
        )
        out.index.name = "param"
        return out

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "dist": self.dist,
            "mean": self.mean,
            "params": {k: float(v) for k, v in self.params.items()},
            "std_errors": {k: float(v) for k, v in self.std_errors.items()},
            "loglik": float(self.loglik),
            "aic": float(self.aic),
            "bic": float(self.bic),
            "n_obs": int(self.n_obs),
            "persistence": float(self.persistence),
            "half_life": float(self.half_life),
            "unconditional_volatility": float(self.unconditional_volatility),
            "converged": bool(self.converged),
            "at_bound": list(self.at_bound),
        }

    # -- forecasting -----------------------------------------------------------

    def _origin_variance(self, origin) -> Tuple[float, object]:
        """sigma2 for the period after ``origin`` (default: end of sample)."""
        if origin is None:
            return self._next_variance, self.returns.index[-1]
        idx = self.returns.index
        if isinstance(origin, (int, np.integer)):
            pos = int(origin)  # integers are positions
        elif origin in idx:
            pos = int(idx.get_loc(origin))
        else:
            pos = int(idx.get_indexer([pd.Timestamp(origin)], method="pad")[0])
            if pos < 0:
                raise KeyError(f"origin {origin!r} is before the sample start")
        if pos < 0:
            pos += len(idx)
        if not 0 <= pos < len(idx):
            raise IndexError(f"origin position {pos} outside the sample")
        if pos == len(idx) - 1:
            return self._next_variance, idx[pos]
        return float(self.conditional_volatility.iloc[pos + 1] ** 2), idx[pos]

    def forecast_variance(self, horizon: int = 22, origin=None) -> pd.DataFrame:
        """Closed-form ``h``-step-ahead variance forecasts.

        ``E[sigma2_{T+h}] = sbar2 + p**(h-1) * (sigma2_{T+1} - sbar2)`` where
        ``p`` is the persistence and ``sbar2`` the unconditional variance.

        Returns a frame indexed by horizon ``h = 1..horizon`` with the
        per-period ``variance`` and ``volatility``, the annualised spot
        volatility, and ``term_vol`` -- the annualised volatility of the
        *cumulative* return over the next ``h`` periods (the term structure).
        """
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        s2_next, _ = self._origin_variance(origin)
        p = self.persistence
        h = np.arange(1, horizon + 1)
        if p < 1:
            sbar = self.unconditional_variance
            var = sbar + p ** (h - 1) * (s2_next - sbar)
        else:
            var = s2_next + (h - 1) * self._p("omega")
        ppy = self.periods_per_year
        out = pd.DataFrame(
            {
                "variance": var,
                "volatility": np.sqrt(var),
                "annualized_vol": np.sqrt(var * ppy),
                "term_vol": np.sqrt(np.cumsum(var) / h * ppy),
            },
            index=pd.Index(h, name="horizon"),
        )
        return out

    def term_structure(
        self, horizons: Iterable[int] = (1, 5, 10, 21, 63, 126, 252), origin=None
    ) -> pd.Series:
        """Annualised volatility of the cumulative return over each horizon."""
        horizons = sorted({int(h) for h in horizons})
        fc = self.forecast_variance(max(horizons), origin=origin)
        return fc.loc[horizons, "term_vol"].rename("term_vol")

    def news_impact(self, eps: ArrayLike | None = None, n: int = 201) -> pd.Series:
        """Next-period variance as a function of today's shock.

        Lagged variance is held at its unconditional level (Engle & Ng 1993).
        ``eps`` defaults to +/-5 unconditional standard deviations.
        """
        sbar = self.unconditional_variance
        if not np.isfinite(sbar):
            sbar = float(np.var(self.residuals))
        if eps is None:
            lim = 5 * np.sqrt(sbar)
            eps = np.linspace(-lim, lim, n)
        eps = np.asarray(eps, dtype=float)
        a, g = self._p("alpha"), self._p("gamma")
        var = self._p("omega") + (a + g * (eps < 0)) * eps**2 + self._p("beta") * sbar
        return pd.Series(var, index=pd.Index(eps, name="shock"), name="variance")

    def value_at_risk(self, levels: Iterable[float] = (0.95, 0.99), origin=None):
        """One-step-ahead VaR and expected shortfall (losses as positive numbers)."""
        s2_next, _ = self._origin_variance(origin)
        sig = np.sqrt(s2_next)
        rows = []
        for lvl in levels:
            lvl = float(lvl)
            if not 0 < lvl < 1:
                raise ValueError(f"VaR level must be in (0, 1); got {lvl}")
            tail = 1 - lvl
            var = -(self.mu + sig * _z_ppf(tail, self.nu))
            es = -self.mu + sig * _z_es(tail, self.nu)
            rows.append({"level": lvl, "volatility": sig, "VaR": var, "ES": es})
        return pd.DataFrame(rows).set_index("level")

    # -- diagnostics -----------------------------------------------------------

    def diagnostics(self, lags: int = 10) -> pd.DataFrame:
        """Residual tests; ``pass`` means the null of a well-specified model holds
        at 5%.

        * ``ljung_box_raw_sq`` -- squared demeaned returns (the clustering the
          model has to explain; *expected* to reject for GARCH-like data).
        * ``ljung_box_z`` / ``ljung_box_z_sq`` -- standardised residuals and
          their squares (df for the squares is ``lags`` minus the number of
          GARCH dynamics parameters).
        * ``arch_lm`` -- Engle's LM test for remaining ARCH effects in ``z``.
        * ``sign_bias`` -- Engle-Ng joint sign/size bias test (rejection means
          an asymmetric model such as GJR should be considered).
        * ``jarque_bera`` -- normality of ``z`` (informational for ``t``).
        * ``ks_dist`` -- KS test of ``z`` against the fitted innovation
          distribution (parameters estimated, so p-values are approximate).
        """
        lags = int(lags)
        if lags < 1:
            raise ValueError("lags must be >= 1")
        z = self.std_residuals.to_numpy()
        e = self.residuals.to_numpy()
        n_dyn = 3 if self.model == "gjr" else 2
        rows = []

        def add(name, stat, p, df, note):
            rows.append(
                {
                    "test": name,
                    "statistic": stat,
                    "p_value": p,
                    "df": df,
                    "pass": bool(p > 0.05) if np.isfinite(p) else False,
                    "note": note,
                }
            )

        q, p = _ljung_box(e**2, lags, lags)
        add("ljung_box_raw_sq", q, p, lags, "clustering in raw returns")
        q, p = _ljung_box(z, lags, lags)
        add("ljung_box_z", q, p, lags, "serial correlation left in z")
        q, p = _ljung_box(z**2, lags, lags - n_dyn)
        add("ljung_box_z_sq", q, p, max(lags - n_dyn, 1), "clustering left in z^2")

        z2 = z**2
        X = np.column_stack([z2[lags - k : len(z2) - k] for k in range(1, lags + 1)])
        lm, df = _lm_regression(z2[lags:], X)
        add("arch_lm", lm, float(stats.chi2.sf(lm, df)), df, "ARCH effects left in z")

        neg = (z[:-1] < 0).astype(float)
        Xs = np.column_stack([neg, neg * z[:-1], (1 - neg) * z[:-1]])
        lm, df = _lm_regression(z2[1:], Xs)
        add(
            "sign_bias",
            lm,
            float(stats.chi2.sf(lm, df)),
            df,
            "asymmetry not captured (consider GJR)",
        )

        jb = stats.jarque_bera(z)
        add("jarque_bera", float(jb.statistic), float(jb.pvalue), 2, "z normality")

        if np.isfinite(self.nu):
            sc = _t_scale(self.nu)
            ks = stats.kstest(z / sc, "t", args=(self.nu,))
        else:
            ks = stats.kstest(z, "norm")
        add(
            "ks_dist",
            float(ks.statistic),
            float(ks.pvalue),
            np.nan,
            f"z vs fitted {self.dist}",
        )
        return pd.DataFrame(rows).set_index("test")


@dataclass
class GarchComparison:
    """Output of :func:`compare_garch_models`."""

    table: pd.DataFrame
    results: Dict[Tuple[str, str], GarchResult]

    @property
    def best(self) -> GarchResult:
        """The lowest-BIC fit."""
        key = self.table["bic"].idxmin()
        return self.results[key]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fit_garch(
    returns: ArrayLike,
    model: str = "garch",
    dist: str = "normal",
    mean: str = "constant",
    periods_per_year: float = 252,
) -> GarchResult:
    """Fit GARCH(1,1) or GJR-GARCH(1,1) by maximum likelihood.

    Parameters
    ----------
    returns : array-like or Series
        One return series (simple or log; decimals or percent). Missing
        values are dropped with a warning; the index is preserved.
    model : {"garch", "gjr"}
        ``"gjr"`` adds the leverage term ``gamma * I(eps < 0) * eps**2``.
    dist : {"normal", "t"}
        Innovation distribution; ``"t"`` is the unit-variance Student-t with
        estimated degrees of freedom ``nu > 2``.
    mean : {"constant", "zero"}
        Estimate a constant mean ``mu`` or fix it at zero.
    periods_per_year : float
        Used only to annualise volatilities (252 daily, 52 weekly, 12 monthly).
    """
    model = _check_choice("model", model, _MODELS)
    dist = _check_choice("dist", dist, _DISTS)
    mean = _check_choice("mean", mean, _MEANS)
    if not periods_per_year > 0:
        raise ValueError("periods_per_year must be positive")
    s = _as_series(returns)
    spec = _Spec(model, dist, mean)
    names = spec.names

    scale = 1.0 / float(s.std())
    r = s.to_numpy() * scale
    res = _optimise(r, spec)
    theta = np.asarray(res.x, dtype=float)
    no_arch = False
    ia = names.index("alpha")
    ig = names.index("gamma") if "gamma" in names else None
    if theta[ia] < 1e-4 and (ig is None or theta[ia] + theta[ig] < 1e-4):
        # Shocks do not enter the variance, so beta only controls the decay
        # from the backcast and is not identified (fits drift to beta ~ 1,
        # omega ~ 0).  Use the constant-variance representation instead.
        res = _optimise(r, spec, fix_dynamics=True)
        theta = np.asarray(res.x, dtype=float)
        no_arch = True

    # Parameters on a bound are held fixed for the curvature.
    bounds = spec.bounds()
    at_bound = []
    for i, (lo, hi) in enumerate(bounds):
        tol = 1e-6 * max(1.0, abs(hi - lo))
        if theta[i] - lo < tol or hi - theta[i] < tol:
            at_bound.append(names[i])
    free = [i for i, nme in enumerate(names) if nme not in at_bound]

    se_rob = np.full(len(names), np.nan)
    se_hes = np.full(len(names), np.nan)
    if free:
        H = _hessian(theta, r, spec, free)
        G = _scores(theta, r, spec, free)
        try:
            Hinv = np.linalg.inv(-H)
            cov_rob = Hinv @ (G.T @ G) @ Hinv
            se_hes[free] = np.sqrt(np.clip(np.diag(Hinv), 0, None))
            se_rob[free] = np.sqrt(np.clip(np.diag(cov_rob), 0, None))
        except np.linalg.LinAlgError:
            pass

    # Map back to original units: mu / s, omega / s^2.
    factor = np.ones(len(names))
    for i, nme in enumerate(names):
        if nme == "mu":
            factor[i] = 1.0 / scale
        elif nme == "omega":
            factor[i] = 1.0 / scale**2
    params = pd.Series(theta * factor, index=names, name="estimate")
    se_rob = pd.Series(se_rob * factor, index=names, name="std_error")
    se_hes = pd.Series(se_hes * factor, index=names, name="std_error_hessian")

    loglik = float(np.sum(_loglik_obs(theta, r, spec))) + len(r) * np.log(scale)

    p = spec.unpack(params.to_numpy())
    eps = s.to_numpy() - p["mu"]
    path = _variance_path(eps, p["omega"], p["alpha"], p["gamma"], p["beta"])
    cond_vol = pd.Series(np.sqrt(path[:-1]), index=s.index, name="conditional_vol")

    result = GarchResult(
        model=model,
        dist=dist,
        mean=mean,
        params=params,
        std_errors=se_rob,
        std_errors_hessian=se_hes,
        loglik=loglik,
        n_obs=len(s),
        converged=bool(res.success),
        message=str(res.message),
        returns=s.rename("return"),
        conditional_volatility=cond_vol,
        periods_per_year=float(periods_per_year),
        at_bound=at_bound,
        _next_variance=float(path[-1]),
    )
    if not result.converged:
        warnings.warn(f"GARCH optimiser did not converge: {res.message}", stacklevel=2)
    if no_arch:
        warnings.warn(
            "no ARCH effect found (alpha = gamma = 0); fitted as constant "
            "variance with beta = 0",
            stacklevel=2,
        )
    elif result.persistence > 0.999:
        warnings.warn(
            f"persistence {result.persistence:.4f} is close to 1 (near-integrated "
            "variance); long-run volatility and half-life are unreliable",
            stacklevel=2,
        )
    return result


def compare_garch_models(
    returns: ArrayLike,
    models: Sequence[str] = _MODELS,
    dists: Sequence[str] = _DISTS,
    mean: str = "constant",
    periods_per_year: float = 252,
    lags: int = 10,
) -> GarchComparison:
    """Fit every ``model x dist`` and rank by BIC with key residual diagnostics."""
    s = _as_series(returns)
    results: Dict[Tuple[str, str], GarchResult] = {}
    rows = []
    for m in models:
        for d in dists:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = fit_garch(
                    s, model=m, dist=d, mean=mean, periods_per_year=periods_per_year
                )
            results[(res.model, res.dist)] = res
            diag = res.diagnostics(lags=lags)
            rows.append(
                {
                    "model": res.model,
                    "dist": res.dist,
                    "loglik": res.loglik,
                    "n_params": res.n_params,
                    "aic": res.aic,
                    "bic": res.bic,
                    "persistence": res.persistence,
                    "half_life": res.half_life,
                    "long_run_vol": res.unconditional_volatility,
                    "lb_z_sq_p": diag.loc["ljung_box_z_sq", "p_value"],
                    "sign_bias_p": diag.loc["sign_bias", "p_value"],
                    "converged": res.converged,
                }
            )
    table = pd.DataFrame(rows).set_index(["model", "dist"]).sort_values("bic")
    table["delta_bic"] = table["bic"] - table["bic"].min()
    return GarchComparison(table=table, results=results)


def simulate_garch(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = 0.0,
    mu: float = 0.0,
    dist: str = "normal",
    nu: float | None = None,
    burn: int = 500,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate ``(returns, conditional_volatility)`` from a (GJR-)GARCH(1,1)."""
    dist = _check_choice("dist", dist, _DISTS)
    pers = alpha + beta + _KAPPA * gamma
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + gamma < 0 or pers >= 1:
        raise ValueError(
            "parameters must satisfy omega>0, alpha,beta>=0, "
            "alpha+gamma>=0 and alpha+beta+gamma/2<1"
        )
    if dist == "t" and (nu is None or nu <= 2):
        raise ValueError("dist='t' needs nu > 2")
    rng = np.random.default_rng(seed)
    total = int(n) + int(burn)
    if dist == "normal":
        z = rng.standard_normal(total)
    else:
        z = rng.standard_t(nu, total) * _t_scale(nu)
    s2 = np.empty(total)
    eps = np.empty(total)
    s2[0] = omega / (1 - pers)
    eps[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, total):
        e = eps[t - 1]
        s2[t] = omega + (alpha + gamma * (e < 0)) * e * e + beta * s2[t - 1]
        eps[t] = np.sqrt(s2[t]) * z[t]
    return mu + eps[burn:], np.sqrt(s2[burn:])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _label(res: GarchResult) -> str:
    return f"{'GJR-GARCH' if res.model == 'gjr' else 'GARCH'}(1,1)-{res.dist}"


def _ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def plot_conditional_volatility(
    result: GarchResult,
    ax: plt.Axes | None = None,
    show_returns: bool = True,
    figsize: Tuple[float, float] = (11, 4.5),
    title: str | None = None,
):
    """Annualised conditional volatility against |returns| and the long-run level."""
    fig, ax = _ax(ax, figsize)
    ppy = result.periods_per_year
    vol = result.annualized_volatility
    x = vol.index
    if show_returns:
        ax.scatter(
            x,
            np.abs(result.residuals) * np.sqrt(ppy),
            s=4,
            color="#9aa5b1",
            alpha=0.5,
            label="|return| (annualised)",
            zorder=1,
        )
    ax.plot(
        x, vol.to_numpy(), color="#c0392b", lw=1.4, label="conditional vol", zorder=3
    )
    lr = result.unconditional_volatility
    if np.isfinite(lr):
        ax.axhline(
            lr, color="#2c3e50", ls="--", lw=1, label=f"long-run {lr:.1%}", zorder=2
        )
    ax.set_ylabel("annualised volatility")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    top = np.nanpercentile(np.abs(result.residuals) * np.sqrt(ppy), 99.5)
    ax.set_ylim(0, max(float(vol.max()) * 1.1, float(top)))
    ax.set_title(title or f"{_label(result)} conditional volatility")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    return fig, ax


def plot_volatility_term_structure(
    result: GarchResult,
    horizon: int = 252,
    origins: Sequence | None = None,
    ax: plt.Axes | None = None,
    figsize: Tuple[float, float] = (8, 4.5),
    title: str | None = None,
):
    """Forecast term structure of annualised volatility from one or more origins.

    The default origin is the end of the sample; ``origins`` adds curves from
    in-sample dates (full-sample parameters, so not point-in-time).
    """
    fig, ax = _ax(ax, figsize)
    curves = [(None, "now")]
    for o in origins or []:
        curves.append((o, str(o)[:10]))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(curves)))
    for (o, lbl), c in zip(curves, colors):
        fc = result.forecast_variance(horizon, origin=o)
        _, at = result._origin_variance(o)
        name = f"from {str(at)[:10]}" if lbl != "now" else f"from end ({str(at)[:10]})"
        ax.plot(fc.index, fc["term_vol"], color=c, lw=1.8, label=name)
    lr = result.unconditional_volatility
    if np.isfinite(lr):
        ax.axhline(lr, color="#2c3e50", ls="--", lw=1, label=f"long-run {lr:.1%}")
    hl = result.half_life
    if np.isfinite(hl) and 1 <= hl <= horizon:
        ax.axvline(
            hl, color="#7f8c8d", ls=":", lw=1, label=f"half-life {hl:.0f} periods"
        )
    ax.set_xlabel("horizon (periods)")
    ax.set_ylabel("annualised vol of cumulative return")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title or f"{_label(result)} volatility term structure")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    return fig, ax


def plot_news_impact(
    results: GarchResult | Sequence[GarchResult] | Mapping[str, GarchResult],
    ax: plt.Axes | None = None,
    annualize: bool = True,
    figsize: Tuple[float, float] = (7, 4.5),
    title: str | None = None,
):
    """News-impact curves (next-period volatility vs today's shock).

    The x-axis is the shock in units of each model's long-run standard
    deviation so curves from different fits share a scale.
    """
    if isinstance(results, GarchResult):
        items = [(_label(results), results)]
    elif isinstance(results, Mapping):
        items = list(results.items())
    else:
        items = [(_label(r), r) for r in results]
    if not items:
        raise ValueError("no results to plot")
    fig, ax = _ax(ax, figsize)
    grid = np.linspace(-5, 5, 401)
    for lbl, res in items:
        sbar = res.unconditional_variance
        sd = np.sqrt(sbar if np.isfinite(sbar) else float(np.var(res.residuals)))
        ni = res.news_impact(grid * sd)
        y = np.sqrt(ni.to_numpy() * (res.periods_per_year if annualize else 1))
        ax.plot(grid, y, lw=1.8, label=lbl)
    ax.axvline(0, color="#7f8c8d", lw=0.8)
    ax.set_xlabel("today's shock (long-run s.d.)")
    ax.set_ylabel("next-period vol" + (" (annualised)" if annualize else ""))
    if annualize:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title or "News-impact curve")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return fig, ax


def plot_standardized_residuals(
    result: GarchResult,
    lags: int = 20,
    axes: Sequence[plt.Axes] | None = None,
    figsize: Tuple[float, float] = (11, 4.2),
):
    """QQ plot of ``z`` vs the fitted distribution and ACF of ``z**2`` vs raw ``r**2``."""
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
    else:
        fig = axes[0].figure
    ax_qq, ax_acf = axes[0], axes[1]
    z = np.sort(result.std_residuals.to_numpy())
    n = len(z)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo = (
        np.array([_z_ppf(p, result.nu) for p in probs])
        if np.isfinite(result.nu)
        else stats.norm.ppf(probs)
    )
    ax_qq.scatter(theo, z, s=6, color="#2980b9", alpha=0.7)
    lim = float(max(np.abs(theo).max(), np.abs(z).max()))
    ax_qq.plot([-lim, lim], [-lim, lim], color="#c0392b", lw=1)
    ax_qq.set_xlabel(f"fitted {result.dist} quantiles")
    ax_qq.set_ylabel("standardised residual")
    ax_qq.set_title("QQ: standardised residuals")
    ax_qq.grid(alpha=0.3)

    k = np.arange(1, lags + 1)
    acf_raw = _acf(result.residuals.to_numpy() ** 2, lags)
    acf_z = _acf(result.std_residuals.to_numpy() ** 2, lags)
    w = 0.4
    ax_acf.bar(k - w / 2, acf_raw, width=w, color="#9aa5b1", label="raw r²")
    ax_acf.bar(k + w / 2, acf_z, width=w, color="#2980b9", label="z²")
    band = 1.96 / np.sqrt(n)
    ax_acf.axhline(band, color="#c0392b", ls="--", lw=0.8)
    ax_acf.axhline(-band, color="#c0392b", ls="--", lw=0.8)
    ax_acf.axhline(0, color="black", lw=0.6)
    ax_acf.set_xlabel("lag")
    ax_acf.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_acf.set_ylabel("autocorrelation")
    ax_acf.set_title("Squared-return ACF: before vs after GARCH")
    ax_acf.legend(frameon=False)
    ax_acf.grid(alpha=0.3)
    fig.tight_layout()
    return fig, np.asarray([ax_qq, ax_acf])


def garch_dashboard(
    result: GarchResult,
    horizon: int = 252,
    lags: int = 20,
    figsize: Tuple[float, float] = (14, 9),
):
    """Four-panel summary: conditional vol, term structure, news impact, residual ACF."""
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3)
    ax_vol = fig.add_subplot(gs[0, :])
    ax_ts = fig.add_subplot(gs[1, 0])
    ax_ni = fig.add_subplot(gs[1, 1])
    ax_acf = fig.add_subplot(gs[1, 2])
    plot_conditional_volatility(result, ax=ax_vol)
    plot_volatility_term_structure(
        result, horizon=horizon, ax=ax_ts, title="Term structure"
    )
    plot_news_impact(result, ax=ax_ni)

    k = np.arange(1, lags + 1)
    n = result.n_obs
    w = 0.4
    ax_acf.bar(
        k - w / 2,
        _acf(result.residuals.to_numpy() ** 2, lags),
        width=w,
        color="#9aa5b1",
        label="raw r²",
    )
    ax_acf.bar(
        k + w / 2,
        _acf(result.std_residuals.to_numpy() ** 2, lags),
        width=w,
        color="#2980b9",
        label="z²",
    )
    ax_acf.axhline(1.96 / np.sqrt(n), color="#c0392b", ls="--", lw=0.8)
    ax_acf.axhline(-1.96 / np.sqrt(n), color="#c0392b", ls="--", lw=0.8)
    ax_acf.axhline(0, color="black", lw=0.6)
    ax_acf.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_acf.set_xlabel("lag")
    ax_acf.set_title("Squared ACF before/after")
    ax_acf.legend(frameon=False, fontsize=9)
    ax_acf.grid(alpha=0.3)

    p = result.params
    txt = ", ".join(f"{k}={v:.3g}" for k, v in p.items())
    fig.suptitle(
        f"{_label(result)}: {txt} | persistence {result.persistence:.3f}, "
        f"half-life {result.half_life:.1f}",
        fontsize=11,
    )
    fig.tight_layout()
    return fig, np.asarray([ax_vol, ax_ts, ax_ni, ax_acf])
