"""Yield-curve fitting: Nelson-Siegel and Svensson curves, factors and key rates.

The **Nelson-Siegel** (1987) zero curve is

    y(t) = b0 + b1 * L1(t / tau1) + b2 * L2(t / tau1)

with ``L1(x) = (1 - exp(-x)) / x`` and ``L2(x) = L1(x) - exp(-x)``.  ``b0`` is
the long-run level (``y(inf)``), ``b0 + b1`` the instantaneous short rate
(``y(0)``) and ``b2`` the size of the hump whose position is set by ``tau1``
(in years).  **Svensson** (1994) adds a second hump
``b3 * L2(t / tau2)`` so the curve can bend twice (e.g. a 2-5y hump and a
20-30y droop).

Conventions
-----------
* Maturities are in **years**.  Rates are **decimals** (0.045 = 4.5%).
* The model curve is a **continuously compounded zero curve**:
  ``discount(t) = exp(-y(t) * t)``.  Zero yields quoted with periodic
  compounding are converted before fitting (``compounding=2`` for
  semiannual, ``1`` annual, ...); :meth:`YieldCurveFit.zero_rate` converts
  back.
* ``kind="par"`` treats the inputs as **par yields** of bonds paying
  ``frequency`` coupons a year, settling on a coupon date (no accrued
  interest): coupon times are ``T, T - 1/f, T - 2/f, ...`` (> 0), so a
  maturity that is not a multiple of ``1/f`` has a short first period that
  still pays a full coupon.  The par yield is then
  ``f * (1 - D(T)) / sum_i D(t_i)``, quoted with compounding ``f``.
* :func:`fit_bond_prices` fits dirty **prices** of arbitrary cash-flow
  bonds.  Price errors are weighted by ``1 / (price * duration)`` so the fit
  minimises (approximately) yield errors; residuals are reported as the
  difference between each bond's continuously compounded yield-to-maturity
  at its observed and at its model price.
* Residuals are always ``observed - fitted`` in **basis points** of the
  observable (zero yield, par yield or yield-to-maturity).

Estimation: for zero yields the betas are linear given the decay
parameters, so they are profiled out by (weighted) least squares while
``tau1`` (and ``tau2 > tau1`` for Svensson) is chosen by a log-spaced grid
search refined with a bounded local optimiser.  For par yields and prices the
same grid seeds a full nonlinear least-squares fit.

Functions
---------
fit_yield_curve, fit_bond_prices
    Fit a curve; return a :class:`YieldCurveFit` (zero/forward/discount/par
    curves, residuals, shape, factors).
nelson_siegel_yield, svensson_yield, nelson_siegel_forward, svensson_forward
    Closed-form curve and instantaneous forward functions.
curve_factors
    Level/slope/curvature time series from a panel of curves (Diebold-Li
    fixed-``tau`` or per-date fits) plus the model-free 3m/2y/10y factors.
classify_curve_shape
    normal / inverted / humped / trough / flat.
bond_cashflows, key_rate_durations
    Fixed-coupon cash flows; key-rate durations, DV01s and effective
    duration against a fitted curve.
parse_tenor
    ``"3M"`` -> 0.25, ``"10Y"`` -> 10.0.
yield_curve_plot, curve_residual_plot, factor_history_plot,
curve_history_plot, key_rate_duration_plot
    Charts.

All computations use numpy/scipy only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

__all__ = [
    "parse_tenor",
    "nelson_siegel_yield",
    "nelson_siegel_forward",
    "svensson_yield",
    "svensson_forward",
    "YieldCurveFit",
    "fit_yield_curve",
    "fit_bond_prices",
    "classify_curve_shape",
    "curve_factors",
    "bond_cashflows",
    "key_rate_durations",
    "yield_curve_plot",
    "curve_residual_plot",
    "factor_history_plot",
    "curve_history_plot",
    "key_rate_duration_plot",
]

Model = Literal["nelson-siegel", "svensson"]
_MODELS = ("nelson-siegel", "svensson")
_COMPOUNDING_NAMES = {
    "continuous": None,
    "annual": 1,
    "semiannual": 2,
    "semi-annual": 2,
    "quarterly": 4,
    "monthly": 12,
}
_DEFAULT_KEYS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
DIEBOLD_LI_TAU = 1.0 / (0.0609 * 12.0)  # lambda = 0.0609 per month


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def parse_tenor(tenor) -> float:
    """Convert a tenor label (``"1M"``, ``"13W"``, ``"2Y"``, ``"18m"``) or a number
    of years to years (float)."""
    if isinstance(tenor, bool):
        raise TypeError("tenor must be a number or a label like '3M'")
    if isinstance(tenor, (int, float, np.integer, np.floating)):
        value = float(tenor)
    else:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([dwmyDWMY])\s*", str(tenor))
        if m is None:
            try:
                value = float(str(tenor))
            except ValueError as exc:
                raise ValueError(f"cannot parse tenor {tenor!r}") from exc
        else:
            n, unit = float(m.group(1)), m.group(2).lower()
            value = n * {"d": 1 / 365.0, "w": 7 / 365.0, "m": 1 / 12.0, "y": 1.0}[unit]
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"tenor must be positive, got {tenor!r}")
    return value


def _compounding(compounding) -> int | None:
    if compounding is None:
        return None
    if isinstance(compounding, str):
        key = compounding.lower()
        if key not in _COMPOUNDING_NAMES:
            raise ValueError(
                f"unknown compounding {compounding!r}; use 'continuous', an "
                "integer frequency or one of " + ", ".join(_COMPOUNDING_NAMES)
            )
        return _COMPOUNDING_NAMES[key]
    if isinstance(compounding, bool) or not isinstance(compounding, (int, np.integer)):
        raise TypeError("compounding must be 'continuous' or an integer frequency")
    if compounding < 1:
        raise ValueError("compounding frequency must be >= 1")
    return int(compounding)


def _to_continuous(y, m: int | None):
    y = np.asarray(y, dtype=float)
    if m is None:
        return y
    if np.any(1.0 + y / m <= 0):
        raise ValueError("periodic yields must exceed -frequency")
    return m * np.log1p(y / m)


def _from_continuous(y, m: int | None):
    y = np.asarray(y, dtype=float)
    if m is None:
        return y
    return m * np.expm1(y / m)


def _l1(x):
    """(1 - exp(-x)) / x with the x -> 0 limit 1."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 - x / 2.0, -np.expm1(-safe) / safe)


def _l2(x):
    x = np.asarray(x, dtype=float)
    return _l1(x) - np.exp(-x)


def _loadings(t, taus) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    cols = [np.ones_like(t), _l1(t / taus[0]), _l2(t / taus[0])]
    if len(taus) > 1:
        cols.append(_l2(t / taus[1]))
    return np.column_stack(cols)


def _forward_loadings(t, taus) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    x1 = t / taus[0]
    cols = [np.ones_like(t), np.exp(-x1), x1 * np.exp(-x1)]
    if len(taus) > 1:
        x2 = t / taus[1]
        cols.append(x2 * np.exp(-x2))
    return np.column_stack(cols)


def nelson_siegel_yield(t, beta0, beta1, beta2, tau):
    """Nelson-Siegel continuously compounded zero yield at maturities ``t``."""
    _check_tau(tau)
    return _loadings(t, (tau,)) @ np.array([beta0, beta1, beta2], dtype=float)


def nelson_siegel_forward(t, beta0, beta1, beta2, tau):
    """Nelson-Siegel instantaneous forward rate at ``t``."""
    _check_tau(tau)
    return _forward_loadings(t, (tau,)) @ np.array([beta0, beta1, beta2], dtype=float)


def svensson_yield(t, beta0, beta1, beta2, beta3, tau1, tau2):
    """Svensson continuously compounded zero yield at maturities ``t``."""
    _check_tau(tau1)
    _check_tau(tau2)
    return _loadings(t, (tau1, tau2)) @ np.array(
        [beta0, beta1, beta2, beta3], dtype=float
    )


def svensson_forward(t, beta0, beta1, beta2, beta3, tau1, tau2):
    """Svensson instantaneous forward rate at ``t``."""
    _check_tau(tau1)
    _check_tau(tau2)
    return _forward_loadings(t, (tau1, tau2)) @ np.array(
        [beta0, beta1, beta2, beta3], dtype=float
    )


def _check_tau(tau):
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive")


def _check_model(model) -> str:
    key = str(model).lower().replace("_", "-").replace(" ", "-")
    if key in ("ns", "nelson-siegel", "nelsonsiegel"):
        return "nelson-siegel"
    if key in ("nss", "svensson", "nelson-siegel-svensson"):
        return "svensson"
    raise ValueError(f"model must be one of {_MODELS}, got {model!r}")


def _coupon_times(maturity: float, frequency: int) -> np.ndarray:
    n = int(np.floor(maturity * frequency + 1e-9))
    times = maturity - np.arange(n + 1) / frequency
    times = times[times > 1e-9]
    return np.sort(times)


def _par_schedule(maturities, frequency: int):
    """Concatenated coupon times and segment starts for a set of maturities."""
    times = [_coupon_times(float(m), frequency) for m in maturities]
    starts = np.cumsum([0] + [len(x) for x in times[:-1]])
    ends = np.cumsum([len(x) for x in times]) - 1
    return np.concatenate(times), starts, ends


def _par_from_discount(discount_fn, maturities, frequency: int, schedule=None):
    times, starts, ends = schedule or _par_schedule(maturities, frequency)
    d = discount_fn(times)
    return frequency * (1.0 - d[ends]) / np.add.reduceat(d, starts)


# ---------------------------------------------------------------------------
# Fit result
# ---------------------------------------------------------------------------


@dataclass
class YieldCurveFit:
    """A fitted Nelson-Siegel or Svensson zero curve.

    Attributes
    ----------
    model : {"nelson-siegel", "svensson"}
    params : dict
        ``beta0``, ``beta1``, ``beta2`` (+ ``beta3``), ``tau1`` (+ ``tau2``).
        Curve rates in these parameters are continuously compounded.
    kind : {"zero", "par", "price"}
        What was fitted.
    maturities, observed, fitted : ndarray
        Observable maturities and observed / fitted values in the *input*
        convention (zero yields in ``compounding``, par yields with
        compounding ``frequency``, or bond prices).
    residuals_bp : pandas.Series
        ``observed - fitted`` in basis points of the observable yield, indexed
        by maturity.
    """

    model: str
    params: dict
    kind: str
    maturities: np.ndarray
    observed: np.ndarray
    fitted: np.ndarray
    residuals_bp: pd.Series
    compounding: int | None = None
    frequency: int = 2
    labels: list | None = None
    success: bool = True
    info: dict = field(default_factory=dict)

    # -- curve evaluation ---------------------------------------------------

    @property
    def betas(self) -> np.ndarray:
        n = 4 if self.model == "svensson" else 3
        return np.array([self.params[f"beta{i}"] for i in range(n)])

    @property
    def taus(self) -> tuple[float, ...]:
        if self.model == "svensson":
            return (self.params["tau1"], self.params["tau2"])
        return (self.params["tau1"],)

    def zero_rate(self, t, compounding="continuous") -> np.ndarray:
        """Zero yield at ``t`` (years), continuous or with periodic compounding."""
        y = _loadings(np.atleast_1d(np.asarray(t, dtype=float)), self.taus) @ self.betas
        return _from_continuous(y, _compounding(compounding))

    def discount(self, t) -> np.ndarray:
        """Discount factor ``exp(-y(t) t)``."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return np.exp(-self.zero_rate(t) * t)

    def forward_rate(self, t, t2=None) -> np.ndarray:
        """Instantaneous forward at ``t``, or the continuously compounded
        forward between ``t`` and ``t2`` when ``t2`` is given."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if t2 is None:
            return _forward_loadings(t, self.taus) @ self.betas
        t2 = np.broadcast_to(np.asarray(t2, dtype=float), t.shape)
        if np.any(t2 <= t):
            raise ValueError("t2 must be greater than t")
        return (self.zero_rate(t2) * t2 - self.zero_rate(t) * t) / (t2 - t)

    def par_yield(self, t, frequency: int | None = None) -> np.ndarray:
        """Par yield (compounding ``frequency``) of a bond maturing at ``t``."""
        freq = self.frequency if frequency is None else _compounding(frequency)
        if freq is None:
            raise ValueError("par yields need a coupon frequency")
        return _par_from_discount(self.discount, np.atleast_1d(t), freq)

    # -- summaries ----------------------------------------------------------

    @property
    def rmse_bp(self) -> float:
        r = self.residuals_bp.to_numpy(dtype=float)
        return float(np.sqrt(np.nanmean(r**2))) if r.size else float("nan")

    @property
    def max_abs_residual_bp(self) -> float:
        return float(np.nanmax(np.abs(self.residuals_bp.to_numpy(dtype=float))))

    def factors(self) -> dict:
        """Model level (``y(inf) = b0``), slope (``y(inf) - y(0) = -b1``) and
        curvature (``b2``) factors, plus the short rate ``y(0)``."""
        b = self.params
        return {
            "level": b["beta0"],
            "slope": -b["beta1"],
            "curvature": b["beta2"],
            "short_rate": b["beta0"] + b["beta1"],
        }

    def shape(self, **kwargs) -> dict:
        """Classify the fitted curve; see :func:`classify_curve_shape`."""
        lo, hi = float(np.min(self.maturities)), float(np.max(self.maturities))
        grid = np.linspace(lo, hi, 200)
        return classify_curve_shape(grid, self.zero_rate(grid), **kwargs)

    def summary(self) -> dict:
        out = {"model": self.model, "kind": self.kind}
        out.update(self.params)
        out.update(
            {
                "rmse_bp": self.rmse_bp,
                "max_abs_residual_bp": self.max_abs_residual_bp,
                "n_obs": int(len(self.maturities)),
                "shape": self.shape()["shape"],
                "success": self.success,
            }
        )
        return out

    def to_frame(self) -> pd.DataFrame:
        """Observed vs fitted values and residuals per observation."""
        return pd.DataFrame(
            {
                "maturity": self.maturities,
                "observed": self.observed,
                "fitted": self.fitted,
                "residual_bp": self.residuals_bp.to_numpy(),
            },
            index=self.labels if self.labels is not None else None,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        p = ", ".join(f"{k}={v:.4g}" for k, v in self.params.items())
        return (
            f"YieldCurveFit({self.model}, {self.kind}, {p}, "
            f"rmse={self.rmse_bp:.2f}bp)"
        )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _default_grid(model: str, bounds, tau_grid):
    lo, hi = bounds
    if tau_grid is not None:
        grid = np.asarray(tau_grid, dtype=float)
        if grid.ndim != 1 or grid.size < 1 or np.any(grid <= 0):
            raise ValueError("tau_grid must be a 1-D array of positive values")
    else:
        grid = np.geomspace(lo, hi, 40 if model == "nelson-siegel" else 25)
    if model == "nelson-siegel":
        return [(float(g),) for g in grid]
    return [(float(a), float(b)) for a, b in combinations(np.sort(grid), 2)]


def _wls(X, y, w):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    resid = y - X @ beta
    return beta, float(np.sum(w * resid**2))


def _prepare(maturities, values, weights, labels=None):
    if isinstance(values, pd.Series) and maturities is None:
        labels = list(values.index)
        maturities = [parse_tenor(m) for m in values.index]
        values = values.to_numpy(dtype=float)
    if maturities is None:
        raise ValueError("maturities are required unless yields is a Series")
    if labels is None:
        labels = list(maturities)
    t = np.array([parse_tenor(m) for m in np.atleast_1d(maturities)], dtype=float)
    y = np.asarray(values, dtype=float).ravel()
    if t.shape != y.shape:
        raise ValueError("maturities and yields must have the same length")
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be non-negative, finite and match yields")
    keep = np.isfinite(y)
    if np.isinf(y).any():
        raise ValueError("yields contain infinite values")
    t, y, w = t[keep], y[keep], w[keep]
    labels = [lab for lab, k in zip(labels, keep) if k]
    order = np.argsort(t, kind="stable")
    return t[order], y[order], w[order], [labels[i] for i in order]


def fit_yield_curve(
    maturities=None,
    yields=None,
    *,
    model: Model = "nelson-siegel",
    kind: Literal["zero", "par"] = "zero",
    compounding="continuous",
    frequency: int = 2,
    weights=None,
    tau_bounds: tuple[float, float] = (0.05, 30.0),
    tau_grid=None,
    tau=None,
) -> YieldCurveFit:
    """Fit a Nelson-Siegel or Svensson curve to zero or par yields.

    Parameters
    ----------
    maturities : sequence of float or tenor labels, optional
        Years (or labels such as ``"3M"``, ``"10Y"``).  May be omitted when
        ``yields`` is a Series indexed by tenor.
    yields : sequence or Series
        Observed yields in decimals.  NaNs are dropped.
    model : {"nelson-siegel", "svensson"}
    kind : {"zero", "par"}
        ``"zero"``: zero-coupon yields quoted with ``compounding``.
        ``"par"``: par yields of bonds paying ``frequency`` coupons a year
        (see the module docstring for the cash-flow convention).
    compounding : "continuous" or int
        Compounding of zero-yield inputs (ignored for par yields, which are
        quoted with compounding ``frequency``).
    weights : sequence, optional
        Non-negative weights of the squared yield errors.
    tau_bounds : (float, float)
        Search range for the decay parameters (years).
    tau_grid : sequence, optional
        Explicit grid for the decay search (default: log-spaced in
        ``tau_bounds``).  For Svensson every pair ``tau1 < tau2`` is tried.
    tau : float or (float, float), optional
        Fix the decay parameter(s) instead of searching (e.g. the Diebold-Li
        ``DIEBOLD_LI_TAU``); for zero yields the fit is then purely linear.

    Returns
    -------
    YieldCurveFit
    """
    model = _check_model(model)
    if kind not in ("zero", "par"):
        raise ValueError(
            "kind must be 'zero' or 'par' (use fit_bond_prices for prices)"
        )
    t, y_obs, w, labels = _prepare(maturities, yields, weights)
    n_beta = 4 if model == "svensson" else 3
    n_tau = n_beta - 2
    if t.size < n_beta + (0 if tau is not None else n_tau):
        raise ValueError(
            f"need at least {n_beta + (0 if tau is not None else n_tau)} "
            f"observations to fit {model}, got {t.size}"
        )
    lo, hi = float(tau_bounds[0]), float(tau_bounds[1])
    if not (0 < lo < hi):
        raise ValueError("tau_bounds must satisfy 0 < low < high")
    freq = _compounding(frequency)
    if kind == "par" and freq is None:
        raise ValueError("par yields need an integer coupon frequency")
    m = _compounding(compounding)

    fixed = None
    if tau is not None:
        fixed = tuple(float(x) for x in np.atleast_1d(tau))
        if len(fixed) != n_tau:
            raise ValueError(f"{model} needs {n_tau} tau value(s)")
        for x in fixed:
            _check_tau(x)

    if kind == "zero":
        y_c = _to_continuous(y_obs, m)
        params, success = _fit_zero(t, y_c, w, model, (lo, hi), tau_grid, fixed)
    else:
        params, success = _fit_par(t, y_obs, w, model, (lo, hi), tau_grid, fixed, freq)

    fit = YieldCurveFit(
        model=model,
        params=params,
        kind=kind,
        maturities=t,
        observed=y_obs,
        fitted=np.zeros_like(y_obs),
        residuals_bp=pd.Series(dtype=float),
        compounding=m,
        frequency=freq if freq is not None else 2,
        labels=labels,
        success=success,
        info={"tau_fixed": fixed is not None, "tau_bounds": (lo, hi)},
    )
    if kind == "zero":
        fitted = _from_continuous(fit.zero_rate(t), m)
    else:
        fitted = fit.par_yield(t, freq)
    fit.fitted = fitted
    fit.residuals_bp = pd.Series((y_obs - fitted) * 1e4, index=t, name="residual_bp")
    fit.residuals_bp.index.name = "maturity"
    return fit


def _pack(model, beta, taus) -> dict:
    out = {f"beta{i}": float(b) for i, b in enumerate(beta)}
    out["tau1"] = float(taus[0])
    if model == "svensson":
        out["tau2"] = float(taus[1])
    return out


def _fit_zero(t, y, w, model, bounds, tau_grid, fixed):
    if fixed is not None:
        beta, _ = _wls(_loadings(t, fixed), y, w)
        return _pack(model, beta, fixed), True

    def sse(taus):
        return _wls(_loadings(t, taus), y, w)[1]

    candidates = _default_grid(model, bounds, tau_grid)
    scores = [sse(c) for c in candidates]
    best = candidates[int(np.argmin(scores))]
    lo, hi = bounds
    success = True
    # Refine in log-tau with the betas profiled out (variable projection).
    if model == "nelson-siegel":
        # Bracket by the neighbouring grid points: the profiled objective can
        # be multimodal in tau, so a wide window lets Brent wander off.
        grid = np.sort([c[0] for c in candidates])
        i = int(np.searchsorted(grid, best[0]))
        left = grid[i - 1] if i > 0 else max(lo * 0.5, best[0] / 1.5)
        right = grid[i + 1] if i + 1 < grid.size else min(hi * 1.5, best[0] * 1.5)
        res = optimize.minimize_scalar(
            lambda u: sse((np.exp(u),)),
            bounds=(np.log(left), np.log(right)),
            method="bounded",
            options={"xatol": 1e-10},
        )
        taus = (float(np.exp(res.x)),) if res.fun <= sse(best) else best
    else:

        def obj(u):
            a, b = np.exp(u[0]), np.exp(u[0] + np.exp(u[1]))
            if b > hi * 1.5:
                return sse((a, hi * 1.5)) + (b - hi * 1.5) ** 2
            return sse((a, b))

        u0 = np.array([np.log(best[0]), np.log(np.log(best[1] / best[0]))])
        res = optimize.minimize(
            obj,
            u0,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-16, "maxiter": 4000},
        )
        a, b = np.exp(res.x[0]), np.exp(res.x[0] + np.exp(res.x[1]))
        if lo * 0.5 <= a <= hi * 1.5 and b <= hi * 1.5 and res.fun <= sse(best):
            taus = (float(a), float(b))
        else:
            taus = best
        success = bool(res.success) or res.fun <= sse(best)
    beta, _ = _wls(_loadings(t, taus), y, w)
    return _pack(model, beta, taus), success


def _nls(residual_fn, n_beta, starts, fixed, bounds):
    """Nonlinear LS over betas (+ log taus unless fixed) from several starts."""
    lo, hi = bounds
    best = None
    for beta0, taus0 in starts:
        if fixed is not None:

            def fun(p):
                return residual_fn(p, fixed)

            x0 = beta0
            lb, ub = -np.inf, np.inf
        else:

            def fun(p):
                return residual_fn(p[:n_beta], tuple(np.exp(p[n_beta:])))

            x0 = np.concatenate([beta0, np.log(taus0)])
            lb = np.r_[np.full(n_beta, -np.inf), np.full(len(taus0), np.log(lo))]
            ub = np.r_[np.full(n_beta, np.inf), np.full(len(taus0), np.log(hi))]
            x0 = np.clip(x0, lb + 1e-12, ub - 1e-12)
        try:
            res = optimize.least_squares(
                fun, x0, bounds=(lb, ub), xtol=1e-14, ftol=1e-14, gtol=1e-14
            )
        except (ValueError, FloatingPointError):  # pragma: no cover - defensive
            continue
        if not np.isfinite(res.cost):
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:  # pragma: no cover - defensive
        raise RuntimeError("yield-curve optimisation failed from every start")
    if fixed is not None:
        beta, taus = best.x, fixed
    else:
        beta, taus = best.x[:n_beta], tuple(np.exp(best.x[n_beta:]))
        if len(taus) == 2 and taus[1] < taus[0]:  # keep tau1 < tau2
            beta = np.array([beta[0], beta[1], beta[3], beta[2]])
            taus = (taus[1], taus[0])
    return beta, taus, bool(best.success)


def _starts(t, y_c, w, model, bounds, tau_grid, fixed, n=8):
    """Seed values from profiled zero-curve fits to (approximate) yields."""
    if fixed is not None:
        beta, _ = _wls(_loadings(t, fixed), y_c, w)
        return [(beta, fixed)]
    candidates = _default_grid(model, bounds, tau_grid)
    scored = []
    for c in candidates:
        beta, s = _wls(_loadings(t, c), y_c, w)
        scored.append((s, beta, c))
    scored.sort(key=lambda x: x[0])
    # Keep the best few, spread over the grid.
    picks, seen = [], set()
    for s, beta, c in scored:
        key = tuple(np.round(np.log(c), 0))
        if key in seen:
            continue
        seen.add(key)
        picks.append((beta, c))
        if len(picks) >= n:
            break
    return picks


def _unpack(model, params):
    n_beta = 4 if model == "svensson" else 3
    beta = np.array([params[f"beta{i}"] for i in range(n_beta)])
    taus = (
        (params["tau1"], params["tau2"]) if model == "svensson" else (params["tau1"],)
    )
    return beta, taus


def _fixed_point_seed(t, obs, w, model, bounds, tau_grid, fixed, implied, z0):
    """Seed for nonlinear fits: repeatedly fit a zero curve ``z`` and shift it by
    the gap between observed and implied (par / YTM) yields.

    Because par yields and yields-to-maturity are close to the zero yield at
    the same maturity, ``z <- z + (obs - implied(fit(z)))`` converges quickly
    to a zero curve whose implied yields match the observations, and each
    step reuses the exact profiled zero-curve fit (global tau grid search).
    """
    z = np.array(z0, dtype=float)
    params = None
    for _ in range(60):
        params, _ = _fit_zero(t, z, w, model, bounds, tau_grid, fixed)
        gap = obs - implied(*_unpack(model, params))
        if not np.all(np.isfinite(gap)):
            break
        if np.max(np.abs(gap)) < 1e-11:
            break
        z = z + gap
    return _unpack(model, params)


def _fit_par(t, y_par, w, model, bounds, tau_grid, fixed, freq):
    n_beta = 4 if model == "svensson" else 3
    sw = np.sqrt(w)
    schedule = _par_schedule(t, freq)

    def implied(beta, taus):
        def disc(tt):
            return np.exp(-(_loadings(tt, taus) @ beta) * tt)

        return _par_from_discount(disc, t, freq, schedule)

    def residual(beta, taus):
        return sw * (implied(beta, taus) - y_par)

    y_c = _to_continuous(y_par, freq)
    seed = _fixed_point_seed(t, y_par, w, model, bounds, tau_grid, fixed, implied, y_c)
    starts = [seed] + _starts(t, y_c, w, model, bounds, tau_grid, fixed, n=3)
    beta, taus, ok = _nls(residual, n_beta, starts, fixed, bounds)
    return _pack(model, beta, taus), ok


def _ytm(times, amounts, price):
    """Continuously compounded yield-to-maturity of a cash-flow bond."""

    def f(r):
        return float(np.sum(amounts * np.exp(-r * times)) - price)

    try:
        return optimize.brentq(f, -0.5, 2.0, xtol=1e-14)
    except ValueError:
        return float("nan")


def _as_bond(bond):
    if isinstance(bond, dict):
        times, amounts = bond["times"], bond["amounts"]
    else:
        times, amounts = bond
    times = np.asarray(times, dtype=float).ravel()
    amounts = np.asarray(amounts, dtype=float).ravel()
    if times.shape != amounts.shape or times.size == 0:
        raise ValueError("each bond needs matching, non-empty times and amounts")
    if np.any(times <= 0) or not np.all(np.isfinite(amounts)):
        raise ValueError("cash-flow times must be positive and amounts finite")
    return times, amounts


def fit_bond_prices(
    bonds,
    prices,
    *,
    model: Model = "nelson-siegel",
    weights=None,
    tau_bounds: tuple[float, float] = (0.05, 30.0),
    tau_grid=None,
    tau=None,
    labels=None,
) -> YieldCurveFit:
    """Fit a curve to dirty prices of cash-flow bonds.

    Parameters
    ----------
    bonds : sequence of (times, amounts) or dicts with those keys
        Cash-flow times in years from settlement and amounts (e.g. from
        :func:`bond_cashflows`).
    prices : sequence of float
        Dirty prices on the same scale as the amounts.
    weights : sequence, optional
        Extra weights multiplying the default ``1 / (price * duration)``
        price-error scaling.

    Residuals are ``ytm(observed price) - ytm(model price)`` in bp
    (continuously compounded), indexed by each bond's final maturity.
    """
    model = _check_model(model)
    cfs = [_as_bond(b) for b in bonds]
    p_obs = np.asarray(prices, dtype=float).ravel()
    if len(cfs) != p_obs.size:
        raise ValueError("bonds and prices must have the same length")
    if np.any(~np.isfinite(p_obs)) or np.any(p_obs <= 0):
        raise ValueError("prices must be positive and finite")
    n_beta = 4 if model == "svensson" else 3
    n_tau = n_beta - 2
    if len(cfs) < n_beta + (0 if tau is not None else n_tau):
        raise ValueError(f"too few bonds to fit {model}")
    w_user = np.ones(len(cfs)) if weights is None else np.asarray(weights, float)
    if w_user.shape != p_obs.shape or np.any(w_user < 0):
        raise ValueError("weights must be non-negative and match prices")
    lo, hi = float(tau_bounds[0]), float(tau_bounds[1])
    fixed = None if tau is None else tuple(float(x) for x in np.atleast_1d(tau))
    if fixed is not None and len(fixed) != n_tau:
        raise ValueError(f"{model} needs {n_tau} tau value(s)")

    mats = np.array([c[0].max() for c in cfs])
    ytm = np.array([_ytm(c[0], c[1], p) for c, p in zip(cfs, p_obs)])
    if not np.all(np.isfinite(ytm)):
        raise ValueError("could not solve a yield-to-maturity for every bond price")
    dur = np.array(
        [
            np.sum(c[0] * c[1] * np.exp(-r * c[0])) / p
            for c, r, p in zip(cfs, ytm, p_obs)
        ]
    )
    scale = np.sqrt(w_user) / (p_obs * np.where(dur > 0, dur, 1.0))

    def model_prices(beta, taus):
        return np.array(
            [np.sum(a * np.exp(-(_loadings(tt, taus) @ beta) * tt)) for tt, a in cfs]
        )

    def residual(beta, taus):
        return scale * (model_prices(beta, taus) - p_obs)

    def implied(beta, taus):
        p = model_prices(beta, taus)
        return np.array([_ytm(c[0], c[1], q) for c, q in zip(cfs, p)])

    seed = _fixed_point_seed(
        mats, ytm, w_user, model, (lo, hi), tau_grid, fixed, implied, ytm
    )
    starts = [seed] + _starts(mats, ytm, w_user, model, (lo, hi), tau_grid, fixed, n=3)
    beta, taus, ok = _nls(residual, n_beta, starts, fixed, (lo, hi))
    params = _pack(model, beta, taus)
    p_fit = model_prices(beta, taus)
    ytm_fit = np.array([_ytm(c[0], c[1], p) for c, p in zip(cfs, p_fit)])
    order = np.argsort(mats, kind="stable")
    labels = list(range(len(cfs))) if labels is None else list(labels)
    resid = pd.Series(
        ((ytm - ytm_fit) * 1e4)[order], index=mats[order], name="residual_bp"
    )
    resid.index.name = "maturity"
    return YieldCurveFit(
        model=model,
        params=params,
        kind="price",
        maturities=mats[order],
        observed=p_obs[order],
        fitted=p_fit[order],
        residuals_bp=resid,
        compounding=None,
        labels=[labels[i] for i in order],
        success=ok,
        info={"ytm": ytm[order], "duration": dur[order]},
    )


# ---------------------------------------------------------------------------
# Shape and factors
# ---------------------------------------------------------------------------


def classify_curve_shape(maturities, yields, *, tolerance_bp: float = 10.0) -> dict:
    """Classify a curve as normal, inverted, humped, trough or flat.

    A curve is ``"flat"`` when its whole range is below ``tolerance_bp``.
    Otherwise it is ``"humped"`` when an interior maximum exceeds the higher
    end-point by more than ``tolerance_bp`` (and by more than any interior
    dip), ``"trough"`` for the mirror case, and ``"normal"`` / ``"inverted"``
    by the sign of long-minus-short.

    Returns a dict with ``shape``, ``spread_bp`` (long - short), ``hump_bp``,
    ``dip_bp``, ``peak_maturity`` and ``trough_maturity``.
    """
    t = np.asarray(maturities, dtype=float)
    y = np.asarray(yields, dtype=float)
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    if t.size < 2:
        raise ValueError("need at least two points to classify a curve")
    order = np.argsort(t)
    t, y = t[order], y[order]
    tol = tolerance_bp / 1e4
    spread = y[-1] - y[0]
    hump = y.max() - max(y[0], y[-1])
    dip = min(y[0], y[-1]) - y.min()
    if y.max() - y.min() < tol:
        shape = "flat"
    elif hump > tol and hump >= dip:
        shape = "humped"
    elif dip > tol:
        shape = "trough"
    else:
        shape = "normal" if spread > 0 else "inverted"
    return {
        "shape": shape,
        "spread_bp": float(spread * 1e4),
        "hump_bp": float(hump * 1e4),
        "dip_bp": float(dip * 1e4),
        "peak_maturity": float(t[np.argmax(y)]),
        "trough_maturity": float(t[np.argmin(y)]),
    }


def _interp_at(t, y, x):
    if t.size < 2 or x < t[0] - 1e-9 or x > t[-1] + 1e-9:
        return np.nan
    return float(np.interp(x, t, y))


def curve_factors(
    panel: pd.DataFrame,
    *,
    model: Model = "nelson-siegel",
    tau=DIEBOLD_LI_TAU,
    compounding="continuous",
    min_points: int | None = None,
    tolerance_bp: float = 10.0,
) -> pd.DataFrame:
    """Level / slope / curvature factors for each row of a yield-curve panel.

    Parameters
    ----------
    panel : DataFrame
        Rows are dates, columns maturities (years or tenor labels), values
        zero yields (decimals) in ``compounding``.  NaNs are skipped per row.
    tau : float, tuple or None
        Fixed decay parameter(s) — the default is Diebold & Li's (2006)
        ``lambda = 0.0609`` per month, which makes the betas directly
        comparable through time and the fit linear.  ``None`` re-estimates
        ``tau`` on every date (better fits, noisier factors).  For Svensson
        pass two values or ``None``.
    min_points : int, optional
        Minimum non-missing maturities per row (default: number of params).

    Returns
    -------
    DataFrame indexed like ``panel`` with ``beta0..``, ``tau1..``, model
    ``level`` (= b0), ``slope`` (= -b1, long minus short), ``curvature``
    (= b2), ``rmse_bp``, ``shape``, and the model-free Diebold-Li factors
    ``level_emp`` (10y), ``slope_emp`` (10y - 3m) and ``curvature_emp``
    (2*2y - 3m - 10y), linearly interpolated from the observed points (NaN
    outside their range).  Rows with too few points are NaN.
    """
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(
            "panel must be a DataFrame (rows = dates, columns = maturities)"
        )
    model = _check_model(model)
    mats = np.array([parse_tenor(c) for c in panel.columns])
    order = np.argsort(mats)
    mats = mats[order]
    values = panel.iloc[:, order].to_numpy(dtype=float)
    n_beta = 4 if model == "svensson" else 3
    if model == "svensson" and tau is not None and np.ndim(tau) == 0:
        raise ValueError("svensson needs two tau values or tau=None")
    need = (
        (n_beta + (0 if tau is not None else n_beta - 2))
        if min_points is None
        else min_points
    )
    m = _compounding(compounding)
    rows = []
    for vals in values:
        ok = np.isfinite(vals)
        rec: dict = {}
        if ok.sum() >= need:
            fit = fit_yield_curve(
                mats[ok], vals[ok], model=model, tau=tau, compounding=compounding
            )
            rec.update(fit.params)
            rec.update(fit.factors())
            rec["rmse_bp"] = fit.rmse_bp
            rec["shape"] = fit.shape(tolerance_bp=tolerance_bp)["shape"]
        y_c = _to_continuous(vals[ok], m)
        t_ok = mats[ok]
        y3m = _interp_at(t_ok, y_c, 0.25)
        y2 = _interp_at(t_ok, y_c, 2.0)
        y10 = _interp_at(t_ok, y_c, 10.0)
        rec["level_emp"] = y10
        rec["slope_emp"] = y10 - y3m
        rec["curvature_emp"] = 2 * y2 - y3m - y10
        rows.append(rec)
    cols = [f"beta{i}" for i in range(n_beta)] + (
        ["tau1", "tau2"] if model == "svensson" else ["tau1"]
    )
    cols += ["level", "slope", "curvature", "short_rate", "rmse_bp", "shape"]
    cols += ["level_emp", "slope_emp", "curvature_emp"]
    out = pd.DataFrame(rows, index=panel.index).reindex(columns=cols)
    out.attrs["model"] = model
    out.attrs["tau"] = tau
    return out


# ---------------------------------------------------------------------------
# Bonds and key-rate durations
# ---------------------------------------------------------------------------


def bond_cashflows(
    maturity: float, coupon: float, *, frequency: int = 2, face: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    """Cash flows of a fixed-coupon bond settling on a coupon date.

    ``coupon`` is the annual rate in decimals.  Returns ``(times, amounts)``
    with ``face * coupon / frequency`` paid at ``maturity - k / frequency``
    (> 0) and the face value added at maturity.
    """
    maturity = parse_tenor(maturity)
    freq = _compounding(frequency)
    if freq is None:
        raise ValueError("frequency must be an integer")
    times = _coupon_times(maturity, freq)
    amounts = np.full(times.shape, face * coupon / freq)
    amounts[-1] += face
    return times, amounts


def _bump_profile(t, keys, i):
    """Triangular bump of 1 at keys[i], 0 at neighbours, flat beyond the ends."""
    t = np.asarray(t, dtype=float)
    k = np.asarray(keys, dtype=float)
    out = np.zeros_like(t)
    if i > 0:
        left = (t >= k[i - 1]) & (t <= k[i])
        out[left] = (t[left] - k[i - 1]) / (k[i] - k[i - 1])
    else:
        out[t <= k[0]] = 1.0
    if i < len(k) - 1:
        right = (t >= k[i]) & (t <= k[i + 1])
        out[right] = np.maximum(out[right], (k[i + 1] - t[right]) / (k[i + 1] - k[i]))
    else:
        out[t >= k[-1]] = 1.0
    return out


def key_rate_durations(
    curve: YieldCurveFit,
    times,
    amounts=None,
    *,
    keys=_DEFAULT_KEYS,
    bump_bp: float = 1.0,
) -> pd.DataFrame:
    """Key-rate durations and DV01s of a cash-flow bond against a fitted curve.

    Each key rate's zero yield is bumped by ``±bump_bp`` with a triangular
    profile (1 at the key, 0 at its neighbours, flat beyond the first and last
    key).  Because the profiles sum to one everywhere, the key-rate durations
    add up to the bond's effective duration under a parallel shift of the
    continuously compounded zero curve.

    Parameters
    ----------
    curve : YieldCurveFit
    times, amounts : array-like
        Cash flows (or pass ``times`` as a ``(times, amounts)`` tuple).
    keys : sequence of float
        Key tenors in years (strictly increasing).

    Returns
    -------
    DataFrame indexed by key tenor with ``krd`` (years), ``dv01`` (price change
    for a 1bp fall in that key rate) and ``share`` of the total, plus a
    ``total`` row whose ``krd`` is the parallel-shift effective duration.
    ``attrs`` hold ``price``, ``effective_duration`` and ``convexity``.
    """
    if amounts is None:
        times, amounts = times
    t, a = _as_bond((times, amounts))
    k = np.array([parse_tenor(x) for x in keys], dtype=float)
    if k.size < 1 or np.any(np.diff(k) <= 0):
        raise ValueError("keys must be strictly increasing")
    if not bump_bp > 0:
        raise ValueError("bump_bp must be positive")
    h = bump_bp / 1e4
    z = curve.zero_rate(t)

    def price(shift):
        return float(np.sum(a * np.exp(-(z + shift) * t)))

    p0 = price(0.0)
    rows = []
    for i in range(k.size):
        prof = _bump_profile(t, k, i)
        up, dn = price(h * prof), price(-h * prof)
        rows.append(
            {
                "krd": (dn - up) / (2 * h * p0),
                "dv01": (dn - up) / (2 * bump_bp),
            }
        )
    out = pd.DataFrame(rows, index=pd.Index(k, name="key"))
    up, dn = price(h), price(-h)
    eff = (dn - up) / (2 * h * p0)
    conv = (up + dn - 2 * p0) / (h**2 * p0)
    total_krd = out["krd"].sum()
    out["share"] = out["krd"] / total_krd if total_krd != 0 else np.nan
    out.loc["total"] = {"krd": eff, "dv01": (dn - up) / (2 * bump_bp), "share": 1.0}
    out.attrs.update(
        {"price": p0, "effective_duration": eff, "convexity": conv, "bump_bp": bump_bp}
    )
    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def yield_curve_plot(
    fit: YieldCurveFit,
    *,
    show_forward: bool = True,
    show_par: bool = False,
    max_maturity: float | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (9, 5),
    title: str | None = None,
):
    """Observed points, fitted zero curve and (optionally) forwards / par curve.

    Rates are shown in percent.  Zero/forward curves are continuously
    compounded; observed zero yields are converted to the same basis, par
    observations are shown against the fitted par curve.  Returns
    ``(fig, ax)``.
    """
    fig, ax = _get_ax(ax, figsize)
    hi = max_maturity or float(fit.maturities.max())
    grid = np.linspace(min(0.01, hi / 100), hi, 300)
    ax.plot(grid, fit.zero_rate(grid) * 100, color="#1f2d4d", lw=2, label="zero (fit)")
    if show_forward:
        ax.plot(
            grid,
            fit.forward_rate(grid) * 100,
            color="#dd8452",
            lw=1.3,
            ls="--",
            label="instantaneous forward",
        )
    if fit.kind == "zero":
        obs = _to_continuous(fit.observed, fit.compounding)
        ax.scatter(
            fit.maturities, obs * 100, color="#c44e52", zorder=3, s=22, label="observed"
        )
    elif fit.kind == "par":
        ax.scatter(
            fit.maturities,
            fit.observed * 100,
            color="#c44e52",
            zorder=3,
            s=22,
            label="observed par",
        )
        show_par = True
    else:
        ax.scatter(
            fit.maturities,
            np.asarray(fit.info["ytm"]) * 100,
            color="#c44e52",
            zorder=3,
            s=22,
            label="observed YTM",
        )
    if show_par:
        pg = np.linspace(max(0.5, grid[0]), hi, 60)
        ax.plot(pg, fit.par_yield(pg) * 100, color="#55a868", lw=1.2, label="par (fit)")
    ax.set_xlabel("maturity (years)")
    ax.set_ylabel("rate (%)")
    if title is None:
        title = (
            f"{fit.model.title()} fit — {fit.shape()['shape']}, "
            f"RMSE {fit.rmse_bp:.1f}bp"
        )
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    return fig, ax


def curve_residual_plot(
    fit: YieldCurveFit,
    *,
    threshold_bp: float | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (9, 3.5),
    title: str | None = "Fit residuals (observed - fitted)",
):
    """Bar chart of residuals in bp per observation; bars beyond
    ``threshold_bp`` (default ``2 * RMSE``) are highlighted.  Returns ``(fig, ax)``."""
    fig, ax = _get_ax(ax, figsize)
    r = fit.residuals_bp.to_numpy(dtype=float)
    thr = 2 * fit.rmse_bp if threshold_bp is None else threshold_bp
    labels = [
        str(lab) if not isinstance(lab, (float, np.floating)) else f"{lab:g}"
        for lab in (fit.labels or fit.maturities)
    ]
    colors = np.where(np.abs(r) > thr, "#c44e52", "#4c72b0")
    x = np.arange(r.size)
    ax.bar(x, r, color=colors)
    ax.axhline(0, color="0.3", lw=0.8)
    if thr > 0:
        for s in (-thr, thr):
            ax.axhline(s, color="#c44e52", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(labels) > 12 else 0, fontsize=8)
    ax.set_ylabel("bp")
    if title:
        ax.set_title(title)
    return fig, ax


def factor_history_plot(
    factors: pd.DataFrame,
    *,
    empirical: bool = True,
    figsize: tuple[float, float] = (10, 7),
    title: str | None = "Yield-curve factors",
):
    """Three stacked panels: level, slope, curvature (model betas, %), with
    the model-free 10y / 10y-3m / 2*2y-3m-10y proxies dashed.  Returns
    ``(fig, axes)``."""
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    for ax, name in zip(axes, ("level", "slope", "curvature")):
        ax.plot(
            factors.index, factors[name] * 100, color="#1f2d4d", lw=1.4, label="model"
        )
        emp = f"{name}_emp"
        if empirical and emp in factors and factors[emp].notna().any():
            ax.plot(
                factors.index,
                factors[emp] * 100,
                color="#dd8452",
                lw=1.0,
                ls="--",
                label="empirical",
            )
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_ylabel(f"{name} (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    if "slope" in factors:
        inv = (factors["slope"] < 0).to_numpy()
        if inv.any():
            idx = factors.index
            start = None
            for i, flag in enumerate(np.r_[inv, False]):
                if flag and start is None:
                    start = i
                elif not flag and start is not None:
                    axes[1].axvspan(
                        idx[start], idx[i - 1], color="#c44e52", alpha=0.12, lw=0
                    )
                    start = None
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def curve_history_plot(
    panel: pd.DataFrame,
    *,
    kind: Literal["heatmap", "surface"] = "heatmap",
    cmap: str = "viridis",
    figsize: tuple[float, float] = (10, 5),
    title: str | None = "Yield-curve history",
):
    """Heatmap (dates x maturity) or 3-D surface of a yield-curve panel (%).

    Columns may be tenor labels; they are sorted by maturity.  Returns
    ``(fig, ax)``.
    """
    if kind not in ("heatmap", "surface"):
        raise ValueError("kind must be 'heatmap' or 'surface'")
    mats = np.array([parse_tenor(c) for c in panel.columns])
    order = np.argsort(mats)
    z = panel.iloc[:, order].to_numpy(dtype=float) * 100
    labels = [str(panel.columns[i]) for i in order]
    if kind == "heatmap":
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(
            z.T, aspect="auto", origin="lower", cmap=cmap, interpolation="nearest"
        )
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        n = len(panel.index)
        ticks = np.unique(np.linspace(0, n - 1, min(n, 8)).astype(int))
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [
                d.strftime("%Y-%m") if hasattr(d, "strftime") else str(d)
                for d in panel.index[ticks]
            ],
            fontsize=8,
        )
        ax.set_ylabel("maturity")
        fig.colorbar(im, ax=ax, label="yield (%)")
    else:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        xi = np.arange(len(panel.index))
        X, Y = np.meshgrid(xi, mats[order], indexing="ij")
        ax.plot_surface(X, Y, np.ma.masked_invalid(z), cmap=cmap, linewidth=0)
        ax.set_xlabel("observation")
        ax.set_ylabel("maturity (years)")
        ax.set_zlabel("yield (%)")
    if title:
        ax.set_title(title)
    return fig, ax


def key_rate_duration_plot(
    krd: pd.DataFrame,
    *,
    value: Literal["krd", "dv01"] = "krd",
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8, 3.5),
    title: str | None = None,
):
    """Bar chart of key-rate durations (or DV01s) from :func:`key_rate_durations`."""
    fig, ax = _get_ax(ax, figsize)
    body = krd.drop(index="total", errors="ignore")
    x = np.arange(len(body))
    ax.bar(x, body[value], color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:g}y" for k in body.index], fontsize=8)
    ax.set_ylabel("years" if value == "krd" else "price per bp")
    if title is None and "total" in krd.index:
        title = f"Key-rate {'durations' if value == 'krd' else 'DV01'} (total {krd.loc['total', value]:.3f})"
    if title:
        ax.set_title(title)
    ax.axhline(0, color="0.3", lw=0.8)
    return fig, ax
