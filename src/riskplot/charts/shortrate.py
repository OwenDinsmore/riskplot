"""Short-rate models: Vasicek, CIR and Hull-White.

Fit one-factor short-rate models to a history of a short rate, check whether
the fitted dynamics are believable (mean reversion, Feller condition, the
chance of negative rates), price zero-coupon bonds and yield curves in closed
form, simulate rate fans, and test point in time whether the model forecasts
the rate better than a random walk.

Models (``dr = kappa (theta - r) dt + sigma r^g dW``)
    **Vasicek** (``g = 0``): Gaussian, rates can go negative.  The exact
    discretisation is an AR(1), ``r_{t+1} = a + b r_t + e``, so the exact
    (conditional) Gaussian MLE is OLS with ``b = exp(-kappa dt)``,
    ``theta = a / (1 - b)`` and ``sigma^2 = s^2 2 kappa / (1 - b^2)``.
    Standard errors come from the delta method on the OLS covariance.
    **CIR** (``g = 1/2``): rates stay non-negative; zero is unattainable when
    the Feller condition ``2 kappa theta >= sigma^2`` holds.  Fitted by exact
    MLE on the non-central chi-square transition density, with standard
    errors from the numerical Hessian.
    **Random walk** (``kappa = 0``): the no-mean-reversion benchmark,
    ``dr = mu dt + sigma dW``.
    All three are conditional likelihoods of the same observations, so
    log-likelihood / AIC / BIC are comparable (:func:`compare_models`).
    **Hull-White** (:class:`HullWhite`): Vasicek with a time-varying
    ``theta(t)`` chosen so the model reproduces a given initial zero curve
    exactly (e.g. ``kappa``/``sigma`` from :func:`fit_vasicek` plus today's
    market curve).

Pricing uses the fitted parameters as risk-neutral parameters (market price
of risk zero) unless ``lam`` is given (``kappa* = kappa + lam``, ``theta* =
kappa theta / kappa*`` for Vasicek).  With historical parameters the model
curve is therefore a "physical-measure" curve; the gap to the market curve
is a term premium, not a pricing error.

Functions
    :func:`fit_vasicek`, :func:`fit_cir`, :func:`fit_random_walk`,
    :func:`compare_models`, :func:`zero_coupon_price`, :func:`yield_curve`,
    :func:`conditional_moments`, :func:`prob_negative`,
    :func:`simulate_paths`, :func:`rate_fan`, :func:`forecast_backtest`.

Plots
    :func:`rate_fan_plot`, :func:`model_curve_plot`,
    :func:`forecast_backtest_plot`, :func:`shortrate_dashboard`.

References: Vasicek (1977); Cox, Ingersoll and Ross (1985); Hull and White
(1990); Feller (1951); Diebold and Mariano (1995); Brigo and Mercurio,
*Interest Rate Models* (2006), ch. 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "ShortRateFit",
    "HullWhite",
    "fit_vasicek",
    "fit_cir",
    "fit_random_walk",
    "compare_models",
    "conditional_moments",
    "zero_coupon_price",
    "yield_curve",
    "prob_negative",
    "simulate_paths",
    "rate_fan",
    "forecast_backtest",
    "rate_fan_plot",
    "model_curve_plot",
    "forecast_backtest_plot",
    "shortrate_dashboard",
]

_MODELS = ("vasicek", "cir", "random_walk")


@dataclass
class ShortRateFit:
    """A fitted short-rate model.

    ``params`` holds ``kappa``, ``theta``, ``sigma`` (``mu``, ``sigma`` for
    the random walk) in annual units; ``se`` their standard errors and
    ``ci`` 95% Wald intervals.  ``loglik`` is the conditional log-likelihood
    of the ``n`` transitions; ``r_last`` the last observed rate.
    """

    model: str
    params: dict
    se: dict
    loglik: float
    n: int
    dt: float
    r_last: float
    ci: dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.params)

    @property
    def aic(self) -> float:
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.k * math.log(self.n) - 2 * self.loglik

    @property
    def half_life(self) -> float:
        """Years for an expected deviation from ``theta`` to halve."""
        kappa = self.params.get("kappa", 0.0)
        return math.log(2) / kappa if kappa > 0 else math.inf

    @property
    def feller(self) -> bool | None:
        """CIR only: ``2 kappa theta >= sigma^2`` (zero is unattainable)."""
        if self.model != "cir":
            return None
        p = self.params
        return 2 * p["kappa"] * p["theta"] >= p["sigma"] ** 2

    @property
    def feller_ratio(self) -> float | None:
        if self.model != "cir":
            return None
        p = self.params
        return 2 * p["kappa"] * p["theta"] / p["sigma"] ** 2

    def summary(self) -> dict:
        out = {"model": self.model, "n": self.n, "dt": self.dt}
        for name, value in self.params.items():
            out[name] = value
            out[f"{name}_se"] = self.se.get(name, np.nan)
        out.update(
            loglik=self.loglik,
            aic=self.aic,
            bic=self.bic,
            half_life=self.half_life,
            long_run_sd=self.long_run_sd,
        )
        if self.model == "cir":
            out["feller_ratio"] = self.feller_ratio
            out["feller"] = self.feller
        return out

    @property
    def long_run_sd(self) -> float:
        """Standard deviation of the stationary distribution."""
        p = self.params
        if self.model == "vasicek":
            return p["sigma"] / math.sqrt(2 * p["kappa"])
        if self.model == "cir":
            return p["sigma"] * math.sqrt(p["theta"] / (2 * p["kappa"]))
        return math.inf


# ----------------------------------------------------------------------------
# Input handling
# ----------------------------------------------------------------------------


def _prepare(rates, dt):
    if isinstance(rates, pd.Series):
        s = rates.dropna()
        if len(s) < 10:
            raise ValueError("need at least 10 observations")
        if dt is None:
            if not isinstance(s.index, pd.DatetimeIndex):
                raise ValueError("dt is required unless rates has a DatetimeIndex")
            # Mean spacing (span / steps): month ends give exactly ~1/12.
            span = (s.index[-1] - s.index[0]).total_seconds()
            dt = span / (len(s) - 1) / (365.25 * 86400)
        x = s.to_numpy(dtype=float)
    else:
        x = np.asarray(rates, dtype=float).ravel()
        x = x[np.isfinite(x)]
        if dt is None:
            raise ValueError("dt is required unless rates has a DatetimeIndex")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if len(x) < 10:
        raise ValueError("need at least 10 observations")
    return x, float(dt)


def _wald_ci(params, se):
    z = stats.norm.ppf(0.975)
    return {k: (v - z * se[k], v + z * se[k]) for k, v in params.items()}


def _jacobian(fun, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(fun(x), dtype=float)
    J = np.empty((f0.size, x.size))
    for i in range(x.size):
        h = eps * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        J[:, i] = (np.asarray(fun(xp)) - np.asarray(fun(xm))) / (2 * h)
    return J


def _hessian(fun, x, eps=1e-4):
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.empty((n, n))
    h = eps * np.maximum(1.0, np.abs(x))
    for i in range(n):
        for j in range(i, n):
            e_i = np.zeros(n)
            e_j = np.zeros(n)
            e_i[i] = h[i]
            e_j[j] = h[j]
            v = (
                fun(x + e_i + e_j)
                - fun(x + e_i - e_j)
                - fun(x - e_i + e_j)
                + fun(x - e_i - e_j)
            ) / (4 * h[i] * h[j])
            H[i, j] = H[j, i] = v
    return H


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------


def _vasicek_ols(x, dt):
    y, z = x[1:], x[:-1]
    n = len(y)
    X = np.column_stack([np.ones(n), z])
    XtX_inv = np.linalg.inv(X.T @ X)
    a, b = XtX_inv @ X.T @ y
    resid = y - a - b * z
    s2 = float(resid @ resid) / n  # MLE divisor
    return a, b, s2, XtX_inv, n


def _vasicek_from_ar(v, dt):
    a, b, s2 = v
    kappa = -math.log(b) / dt
    theta = a / (1 - b)
    sigma = math.sqrt(s2 * 2 * kappa / (1 - b * b))
    return np.array([kappa, theta, sigma])


def fit_vasicek(rates, dt: float | None = None) -> ShortRateFit:
    """Exact MLE of the Vasicek model (AR(1) on the observed rates).

    Raises ``ValueError`` when the AR coefficient is not in ``(0, 1)`` (no
    mean reversion in the sample; use :func:`fit_random_walk`).
    """
    x, dt = _prepare(rates, dt)
    a, b, s2, XtX_inv, n = _vasicek_ols(x, dt)
    if not 0 < b < 1:
        raise ValueError(
            f"AR(1) coefficient {b:.4f} is outside (0, 1): no mean reversion "
            "in this sample"
        )
    kappa, theta, sigma = _vasicek_from_ar((a, b, s2), dt)
    cov = np.zeros((3, 3))
    cov[:2, :2] = s2 * n / (n - 2) * XtX_inv
    cov[2, 2] = 2 * s2 * s2 / n
    J = _jacobian(lambda v: _vasicek_from_ar(v, dt), [a, b, s2])
    se_vec = np.sqrt(np.clip(np.diag(J @ cov @ J.T), 0, None))
    loglik = -0.5 * n * (math.log(2 * math.pi * s2) + 1)
    params = {"kappa": kappa, "theta": theta, "sigma": sigma}
    se = dict(zip(params, se_vec))
    return ShortRateFit(
        "vasicek", params, se, loglik, n, dt, float(x[-1]), _wald_ci(params, se)
    )


def _cir_loglik(kappa, theta, sigma, x, dt):
    if kappa <= 0 or theta <= 0 or sigma <= 0:
        return -np.inf
    e = math.exp(-kappa * dt)
    c = 2 * kappa / (sigma**2 * (1 - e))
    df = 4 * kappa * theta / sigma**2
    nc = 2 * c * x[:-1] * e
    ll = stats.ncx2.logpdf(2 * c * x[1:], df, nc) + math.log(2 * c)
    return float(np.sum(ll))


def fit_cir(rates, dt: float | None = None, floor: float | None = None) -> ShortRateFit:
    """Exact MLE of the CIR model on the non-central chi-square density.

    Rates must be positive; pass ``floor`` (e.g. ``1e-4``) to clip zero or
    negative observations instead of raising.
    """
    x, dt = _prepare(rates, dt)
    if floor is not None:
        x = np.maximum(x, floor)
    if np.any(x <= 0):
        raise ValueError("CIR needs positive rates; pass floor= to clip them")
    # Starting values: AR(1) mean reversion and the sqrt-scaled residual vol.
    a, b, s2, _, _ = _vasicek_ols(x, dt)
    b = min(max(b, 1e-4), 1 - 1e-6)
    k0 = -math.log(b) / dt
    th0 = max(a / (1 - b), float(np.mean(x)) * 0.5) if a > 0 else float(np.mean(x))
    sig0 = math.sqrt(s2 / dt / max(float(np.mean(x)), 1e-8))
    start = np.log([k0, th0, sig0])

    def nll(u):
        k, th, sg = np.exp(u)
        v = _cir_loglik(k, th, sg, x, dt)
        return 1e12 if not np.isfinite(v) else -v

    res = optimize.minimize(
        nll,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000},
    )
    res = optimize.minimize(nll, res.x, method="L-BFGS-B")
    kappa, theta, sigma = np.exp(res.x)
    params = {"kappa": float(kappa), "theta": float(theta), "sigma": float(sigma)}
    H = _hessian(lambda p: -_cir_loglik(*p, x, dt), np.array(list(params.values())))
    try:
        cov = np.linalg.inv(H)
        se_vec = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se_vec = np.full(3, np.nan)
    se = dict(zip(params, se_vec))
    loglik = -float(res.fun)
    return ShortRateFit(
        "cir", params, se, loglik, len(x) - 1, dt, float(x[-1]), _wald_ci(params, se)
    )


def fit_random_walk(rates, dt: float | None = None) -> ShortRateFit:
    """Gaussian random walk with drift, ``dr = mu dt + sigma dW``."""
    x, dt = _prepare(rates, dt)
    d = np.diff(x)
    n = len(d)
    m = float(d.mean())
    s2 = float(((d - m) ** 2).mean())
    mu = m / dt
    sigma = math.sqrt(s2 / dt)
    loglik = -0.5 * n * (math.log(2 * math.pi * s2) + 1)
    params = {"mu": mu, "sigma": sigma}
    se = {"mu": math.sqrt(s2 / n) / dt, "sigma": sigma / math.sqrt(2 * n)}
    return ShortRateFit(
        "random_walk", params, se, loglik, n, dt, float(x[-1]), _wald_ci(params, se)
    )


def compare_models(rates, dt: float | None = None, floor: float | None = None):
    """Fit random walk, Vasicek and CIR; table of fits ranked by AIC.

    A model that cannot be fitted (no mean reversion, non-positive rates for
    CIR) gets a row with ``error`` set and NaN statistics.
    """
    rows = []
    for name, fitter in (
        ("random_walk", lambda: fit_random_walk(rates, dt)),
        ("vasicek", lambda: fit_vasicek(rates, dt)),
        ("cir", lambda: fit_cir(rates, dt, floor=floor)),
    ):
        try:
            row = fitter().summary()
            row["error"] = ""
        except ValueError as exc:
            row = {"model": name, "loglik": np.nan, "aic": np.nan, "bic": np.nan}
            row["error"] = str(exc)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("model")
    out["delta_aic"] = out["aic"] - out["aic"].min()
    w = np.exp(-0.5 * out["delta_aic"].fillna(np.inf))
    out["aic_weight"] = w / w.sum()
    return out.sort_values("aic", na_position="last")


# ----------------------------------------------------------------------------
# Moments, pricing, probabilities
# ----------------------------------------------------------------------------


def _risk_neutral(fit: ShortRateFit, lam: float):
    p = fit.params
    if fit.model not in ("vasicek", "cir"):
        raise ValueError("pricing needs a vasicek or cir fit")
    kappa = p["kappa"] + lam
    if kappa <= 0:
        raise ValueError("kappa + lam must be positive")
    theta = p["kappa"] * p["theta"] / kappa
    return kappa, theta, p["sigma"]


def conditional_moments(fit: ShortRateFit, r0: float | None, horizons):
    """Mean and standard deviation of ``r_{t+h}`` given ``r_t = r0``.

    ``horizons`` in years.  For the random walk the mean drifts at ``mu``.
    """
    r0 = fit.r_last if r0 is None else float(r0)
    h = np.atleast_1d(np.asarray(horizons, dtype=float))
    p = fit.params
    if fit.model == "random_walk":
        mean = r0 + p["mu"] * h
        sd = p["sigma"] * np.sqrt(h)
    else:
        k, th, sg = p["kappa"], p["theta"], p["sigma"]
        e = np.exp(-k * h)
        mean = th + (r0 - th) * e
        if fit.model == "vasicek":
            var = sg**2 * (1 - e**2) / (2 * k)
        else:
            var = r0 * sg**2 / k * (e - e**2) + th * sg**2 / (2 * k) * (1 - e) ** 2
        sd = np.sqrt(var)
    return pd.DataFrame({"mean": mean, "sd": sd}, index=pd.Index(h, name="horizon"))


def zero_coupon_price(
    fit: ShortRateFit, maturities, r0: float | None = None, lam: float = 0.0
):
    """Closed-form zero-coupon bond prices ``P(0, T)`` for Vasicek / CIR."""
    r0 = fit.r_last if r0 is None else float(r0)
    T = np.atleast_1d(np.asarray(maturities, dtype=float))
    if np.any(T < 0):
        raise ValueError("maturities must be non-negative")
    k, th, sg = _risk_neutral(fit, lam)
    if fit.model == "vasicek":
        B = (1 - np.exp(-k * T)) / k
        lnA = (th - sg**2 / (2 * k**2)) * (B - T) - sg**2 * B**2 / (4 * k)
        return np.exp(lnA - B * r0)
    h = math.sqrt(k * k + 2 * sg * sg)
    eh = np.expm1(h * T)
    den = 2 * h + (k + h) * eh
    B = 2 * eh / den
    lnA = (2 * k * th / sg**2) * (math.log(2 * h) + (k + h) * T / 2 - np.log(den))
    return np.exp(lnA - B * r0)


def yield_curve(
    fit: ShortRateFit, maturities, r0: float | None = None, lam: float = 0.0
) -> pd.Series:
    """Continuously compounded model zero yields ``-ln P(0,T) / T``."""
    T = np.atleast_1d(np.asarray(maturities, dtype=float))
    if np.any(T <= 0):
        raise ValueError("maturities must be positive")
    P = zero_coupon_price(fit, T, r0, lam)
    return pd.Series(
        -np.log(P) / T, index=pd.Index(T, name="maturity"), name=f"{fit.model}_yield"
    )


def prob_negative(
    fit: ShortRateFit, horizons, r0: float | None = None, level: float = 0.0
) -> pd.Series:
    """``P(r_{t+h} < level)``: exact for Vasicek / random walk, 0 for CIR
    when ``level <= 0``; for CIR and ``level > 0`` uses the exact
    non-central chi-square law."""
    r0 = fit.r_last if r0 is None else float(r0)
    h = np.atleast_1d(np.asarray(horizons, dtype=float))
    if fit.model == "cir":
        if level <= 0:
            out = np.zeros_like(h)
        else:
            p = fit.params
            k, th, sg = p["kappa"], p["theta"], p["sigma"]
            e = np.exp(-k * h)
            c = 2 * k / (sg**2 * (1 - e))
            out = stats.ncx2.cdf(2 * c * level, 4 * k * th / sg**2, 2 * c * r0 * e)
    else:
        m = conditional_moments(fit, r0, h)
        out = stats.norm.cdf((level - m["mean"].to_numpy()) / m["sd"].to_numpy())
    return pd.Series(out, index=pd.Index(h, name="horizon"), name="prob_below")


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------


def simulate_paths(
    fit: ShortRateFit,
    horizon: float,
    steps: int,
    n_paths: int = 1000,
    r0: float | None = None,
    seed=None,
):
    """Exact-transition simulation; returns ``(times, paths)`` with ``paths``
    of shape ``(n_paths, steps + 1)``."""
    if steps < 1 or n_paths < 1 or horizon <= 0:
        raise ValueError("need horizon > 0, steps >= 1, n_paths >= 1")
    rng = np.random.default_rng(seed)
    r0 = fit.r_last if r0 is None else float(r0)
    dt = horizon / steps
    t = np.linspace(0, horizon, steps + 1)
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = r0
    p = fit.params
    if fit.model == "random_walk":
        inc = p["mu"] * dt + p["sigma"] * math.sqrt(dt) * rng.standard_normal(
            (n_paths, steps)
        )
        paths[:, 1:] = r0 + np.cumsum(inc, axis=1)
        return t, paths
    k, th, sg = p["kappa"], p["theta"], p["sigma"]
    e = math.exp(-k * dt)
    if fit.model == "vasicek":
        sd = sg * math.sqrt((1 - e * e) / (2 * k))
        z = rng.standard_normal((n_paths, steps))
        for i in range(steps):
            paths[:, i + 1] = th + (paths[:, i] - th) * e + sd * z[:, i]
    else:
        c = 2 * k / (sg**2 * (1 - e))
        df = 4 * k * th / sg**2
        for i in range(steps):
            nc = 2 * c * paths[:, i] * e
            paths[:, i + 1] = rng.noncentral_chisquare(df, np.maximum(nc, 1e-300)) / (
                2 * c
            )
    return t, paths


def rate_fan(
    fit: ShortRateFit,
    horizon: float = 5.0,
    steps: int = 60,
    n_paths: int = 2000,
    quantiles=(0.05, 0.25, 0.5, 0.75, 0.95),
    r0: float | None = None,
    seed=None,
) -> pd.DataFrame:
    """Simulated quantile fan of the short rate, with the exact conditional
    mean and ``P(r < 0)`` by horizon."""
    t, paths = simulate_paths(fit, horizon, steps, n_paths, r0, seed)
    q = np.quantile(paths, quantiles, axis=0).T
    out = pd.DataFrame(
        q, index=pd.Index(t, name="horizon"), columns=[f"q{x:g}" for x in quantiles]
    )
    out["mean_exact"] = conditional_moments(fit, r0, t)["mean"].to_numpy()
    out["mean_sim"] = paths.mean(axis=0)
    start = fit.r_last if r0 is None else float(r0)
    pneg = np.empty(len(t))
    pneg[0] = float(start < 0)
    pneg[1:] = prob_negative(fit, t[1:], start).to_numpy()
    out["prob_negative"] = pneg
    out["share_negative_sim"] = (paths < 0).mean(axis=0)
    return out


# ----------------------------------------------------------------------------
# Hull-White
# ----------------------------------------------------------------------------


class HullWhite:
    """One-factor Hull-White model fitted exactly to an initial zero curve.

    ``dr = (theta(t) - kappa r) dt + sigma dW``.  ``maturities`` (years) and
    ``zero_yields`` (continuously compounded) define ``P(0, T)``; ``-ln P``
    is interpolated linearly, so instantaneous forwards are piecewise
    constant and the curve is reproduced exactly at every node.
    """

    def __init__(self, kappa: float, sigma: float, maturities, zero_yields):
        if kappa <= 0 or sigma <= 0:
            raise ValueError("kappa and sigma must be positive")
        T = np.asarray(maturities, dtype=float)
        y = np.asarray(zero_yields, dtype=float)
        if T.shape != y.shape or T.size < 1 or np.any(T <= 0):
            raise ValueError("need matching positive maturities and yields")
        order = np.argsort(T)
        self.kappa, self.sigma = float(kappa), float(sigma)
        self._T = np.concatenate([[0.0], T[order]])
        self._lnP = np.concatenate([[0.0], -(y[order] * T[order])])

    @classmethod
    def from_fit(cls, fit: ShortRateFit, maturities, zero_yields):
        if fit.model != "vasicek":
            raise ValueError("HullWhite.from_fit needs a vasicek fit")
        return cls(fit.params["kappa"], fit.params["sigma"], maturities, zero_yields)

    def initial_price(self, T):
        T = np.asarray(T, dtype=float)
        slope_last = (self._lnP[-1] - self._lnP[-2]) / (self._T[-1] - self._T[-2])
        lnP = np.interp(T, self._T, self._lnP)
        beyond = T > self._T[-1]
        lnP = np.where(beyond, self._lnP[-1] + slope_last * (T - self._T[-1]), lnP)
        return np.exp(lnP)

    def forward(self, t):
        """Instantaneous forward ``f(0, t)`` (right-continuous)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        f = -np.diff(self._lnP) / np.diff(self._T)
        idx = np.clip(np.searchsorted(self._T, t, side="right") - 1, 0, len(f) - 1)
        return f[idx]

    @property
    def r0(self) -> float:
        return float(self.forward(0.0)[0])

    def alpha(self, t):
        """Mean of ``r(t)`` under Q: ``f(0,t) + sigma^2/(2 kappa^2)(1-e^{-kt})^2``."""
        t = np.asarray(t, dtype=float)
        k, s = self.kappa, self.sigma
        return self.forward(t) + s**2 / (2 * k**2) * (1 - np.exp(-k * t)) ** 2

    def zero_price(self, t: float, T, r_t):
        """``P(t, T)`` given the short rate ``r_t`` at time ``t``."""
        T = np.asarray(T, dtype=float)
        r_t = np.asarray(r_t, dtype=float)
        k, s = self.kappa, self.sigma
        B = (1 - np.exp(-k * (T - t))) / k
        f = self.forward(t)[0]
        lnA = (
            np.log(self.initial_price(T) / self.initial_price(t))
            + B * f
            - s**2 / (4 * k) * (1 - math.exp(-2 * k * t)) * B**2
        )
        return np.exp(lnA - B * r_t)

    def simulate(self, horizon: float, steps: int, n_paths: int = 1000, seed=None):
        """Exact simulation ``r(t) = alpha(t) + x(t)``, ``x`` an OU from 0."""
        rng = np.random.default_rng(seed)
        dt = horizon / steps
        t = np.linspace(0, horizon, steps + 1)
        e = math.exp(-self.kappa * dt)
        sd = self.sigma * math.sqrt((1 - e * e) / (2 * self.kappa))
        x = np.zeros((n_paths, steps + 1))
        z = rng.standard_normal((n_paths, steps))
        for i in range(steps):
            x[:, i + 1] = x[:, i] * e + sd * z[:, i]
        return t, x + self.alpha(t)[None, :]


# ----------------------------------------------------------------------------
# Point-in-time forecast backtest
# ----------------------------------------------------------------------------


def _nw_var(d, lags):
    d = d - d.mean()
    n = len(d)
    v = float(d @ d) / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        v += 2 * w * float(d[L:] @ d[:-L]) / n
    return v


def forecast_backtest(
    rates,
    dt: float | None = None,
    horizon: int = 12,
    min_train: int = 120,
    refit_every: int = 1,
    models=("vasicek",),
    floor: float | None = None,
):
    """Expanding-window forecasts of ``r_{t+horizon}`` vs a random walk.

    At each origin ``t`` the model is fitted on observations ``0..t`` only
    (refitted every ``refit_every`` origins) and forecasts the conditional
    mean ``horizon`` steps ahead; the random walk forecasts ``r_t``.  A
    window with no mean reversion falls back to the random-walk forecast
    (counted in ``n_fallback``).  The Diebold-Mariano statistic uses
    squared-error differences with a Newey-West variance (``horizon - 1``
    lags); negative ``dm_t`` means the model beats the random walk.

    Returns ``{"table": DataFrame, "forecasts": DataFrame}``.
    """
    x, dt = _prepare(rates, dt)
    index = rates.dropna().index if isinstance(rates, pd.Series) else None
    n = len(x)
    if horizon < 1 or min_train < 10 or min_train + horizon >= n:
        raise ValueError("need horizon >= 1, min_train >= 10, min_train + horizon < n")
    for m in models:
        if m not in ("vasicek", "cir"):
            raise ValueError(f"unknown model {m!r}")
    origins = np.arange(min_train - 1, n - horizon)
    fc = {m: np.empty(len(origins)) for m in models}
    fallback = dict.fromkeys(models, 0)
    current = dict.fromkeys(models)
    for j, t in enumerate(origins):
        for m in models:
            if j % refit_every == 0:
                try:
                    current[m] = (
                        fit_vasicek(x[: t + 1], dt)
                        if m == "vasicek"
                        else fit_cir(x[: t + 1], dt, floor=floor)
                    )
                except ValueError:
                    current[m] = None
            fit = current[m]
            if fit is None:
                fc[m][j] = x[t]
                fallback[m] += 1
            else:
                fc[m][j] = conditional_moments(fit, x[t], horizon * dt)["mean"].iloc[0]
    actual = x[origins + horizon]
    rw = x[origins]
    e_rw = actual - rw
    rows = []
    for m in models:
        e = actual - fc[m]
        d = e**2 - e_rw**2
        var = _nw_var(d, horizon - 1)
        dm = d.mean() / math.sqrt(var / len(d)) if var > 0 else np.nan
        rows.append(
            {
                "model": m,
                "n_forecasts": len(d),
                "rmse": math.sqrt(float(np.mean(e**2))),
                "rw_rmse": math.sqrt(float(np.mean(e_rw**2))),
                "rmse_ratio": math.sqrt(float(np.mean(e**2)) / float(np.mean(e_rw**2))),
                "dm_t": dm,
                "p_value": 2 * stats.norm.sf(abs(dm)) if np.isfinite(dm) else np.nan,
                "n_fallback": fallback[m],
            }
        )
    idx = index[origins] if index is not None else pd.Index(origins, name="origin")
    forecasts = pd.DataFrame({"origin_rate": rw, "actual": actual}, index=idx)
    for m in models:
        forecasts[f"{m}_forecast"] = fc[m]
    return {"table": pd.DataFrame(rows).set_index("model"), "forecasts": forecasts}


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------


def rate_fan_plot(
    rates,
    fit: ShortRateFit,
    horizon: float = 5.0,
    steps: int = 60,
    n_paths: int = 2000,
    seed=0,
    ax=None,
):
    """History plus simulated 5-95% / 25-75% fan and the exact mean."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    s = rates.dropna() if isinstance(rates, pd.Series) else pd.Series(rates)
    fan = rate_fan(fit, horizon, steps, n_paths, seed=seed)
    if isinstance(s.index, pd.DatetimeIndex):
        x_hist = s.index
        future = s.index[-1] + pd.to_timedelta(fan.index.to_numpy() * 365.25, unit="D")
    else:
        x_hist = np.arange(len(s)) * fit.dt
        future = x_hist[-1] + fan.index.to_numpy()
    ax.plot(x_hist, s.to_numpy(), color="0.2", lw=1, label="history")
    ax.fill_between(
        future, fan["q0.05"], fan["q0.95"], color="C0", alpha=0.18, label="5-95%"
    )
    ax.fill_between(
        future, fan["q0.25"], fan["q0.75"], color="C0", alpha=0.35, label="25-75%"
    )
    ax.plot(future, fan["mean_exact"], color="C0", lw=1.5, label="expected")
    if fit.model != "random_walk":
        ax.axhline(fit.params["theta"], color="C3", ls="--", lw=1, label="theta")
    ax.axhline(0, color="0.5", lw=0.6)
    p5 = prob_negative(fit, [min(horizon, 5.0)]).iloc[0]
    ax.set_title(f"{fit.model} fan (P(r<0) at {min(horizon, 5.0):g}y = {p5:.1%})")
    ax.set_ylabel("short rate")
    ax.legend(loc="best", fontsize=8)
    return ax.figure, ax


def model_curve_plot(
    fits,
    maturities=None,
    r0: float | None = None,
    market: pd.Series | None = None,
    ax=None,
):
    """Model zero curves (one per Vasicek/CIR fit) with an optional market
    curve (``Series`` of yields indexed by maturity in years)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    T = np.linspace(0.25, 30, 120) if maturities is None else np.asarray(maturities)
    for fit in fits:
        if fit.model in ("vasicek", "cir"):
            ax.plot(T, yield_curve(fit, T, r0), label=fit.model)
    if market is not None:
        ax.plot(market.index, market.to_numpy(), "ko", ms=4, label="market")
    ax.set_xlabel("maturity (years)")
    ax.set_ylabel("zero yield")
    ax.set_title("Model yield curves (market price of risk = 0)")
    ax.legend(fontsize=8)
    return ax.figure, ax


def forecast_backtest_plot(backtest: dict, ax=None):
    """Cumulative squared-error advantage of each model over the random walk
    (falling line = model better)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    f = backtest["forecasts"]
    e_rw = (f["actual"] - f["origin_rate"]) ** 2
    for col in [c for c in f.columns if c.endswith("_forecast")]:
        m = col[: -len("_forecast")]
        cum = ((f["actual"] - f[col]) ** 2 - e_rw).cumsum()
        row = backtest["table"].loc[m]
        ax.plot(
            f.index,
            cum,
            label=f"{m} (RMSE ratio {row.rmse_ratio:.2f}, " f"DM t {row.dm_t:.2f})",
        )
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_title("Point-in-time forecast vs random walk: cumulative SE difference")
    ax.legend(fontsize=8)
    return ax.figure, ax


def shortrate_dashboard(
    rates,
    dt: float | None = None,
    horizon: int = 12,
    min_train: int = 120,
    refit_every: int = 6,
    floor: float | None = None,
    market: pd.Series | None = None,
    seed=0,
):
    """Four panels: Vasicek fan, model curves, AIC comparison, backtest."""
    table = compare_models(rates, dt, floor=floor)
    fits = []
    for fitter in (lambda: fit_vasicek(rates, dt), lambda: fit_cir(rates, dt, floor)):
        try:
            fits.append(fitter())
        except ValueError:
            pass
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    main = fits[0] if fits else fit_random_walk(rates, dt)
    rate_fan_plot(rates, main, seed=seed, ax=axes[0, 0])
    if fits:
        model_curve_plot(fits, market=market, ax=axes[0, 1])
    else:
        axes[0, 1].text(0.5, 0.5, "no mean-reverting fit", ha="center")
    ok = table["aic"].dropna()
    axes[1, 0].bar(ok.index, ok - ok.min(), color=["C0", "C1", "C2"][: len(ok)])
    axes[1, 0].set_title("AIC relative to best (lower = better)")
    models = tuple(f.model for f in fits)
    if models:
        bt = forecast_backtest(
            rates, dt, horizon, min_train, refit_every, models, floor
        )
        forecast_backtest_plot(bt, ax=axes[1, 1])
    fig.tight_layout()
    return fig
