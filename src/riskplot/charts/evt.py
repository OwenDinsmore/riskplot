"""Extreme value theory (peaks over threshold) tail-risk analytics and charts.

Historical and Gaussian VaR both struggle far in the tail: the empirical
quantile has only a handful of observations beyond it (and none beyond the
worst loss), while the normal distribution understates fat tails.  The
peaks-over-threshold (POT) method fits a generalised Pareto distribution
(GPD) to the losses that exceed a high threshold ``u`` and extrapolates the
tail from it (Pickands-Balkema-de Haan theorem).

Conventions
-----------
Everything works on **losses** (positive = bad).  Pass returns with
``losses=False`` and they are negated.  The GPD is parameterised by shape
``xi`` (tail index; ``xi > 0`` = heavy, power-law tail, ``xi = 0`` =
exponential, ``xi < 0`` = bounded tail) and scale ``sigma``::

    P(L - u > y | L > u) = (1 + xi * y / sigma) ** (-1 / xi)

Tail estimators (McNeil, Frey & Embrechts, *Quantitative Risk Management*)::

    VaR_p = u + sigma / xi * (((n / N_u) * (1 - p)) ** -xi - 1)
    ES_p  = (VaR_p + sigma - xi * u) / (1 - xi)         (xi < 1)

Main entry points
-----------------
- :func:`fit_gpd` - maximum-likelihood GPD fit over a threshold with
  observed-information standard errors (probability-weighted-moment
  fallback), tail VaR/ES with profile-likelihood confidence intervals.
- :func:`mean_excess`, :func:`threshold_stability`, :func:`hill_estimates` -
  threshold-choice diagnostics.
- :func:`suggest_threshold` - lowest threshold whose shape estimate agrees
  with every higher threshold's estimate.
- :func:`tail_risk_table` - EVT vs empirical vs normal VaR/ES side by side.
- Plots: :func:`mean_excess_plot`, :func:`threshold_stability_plot`,
  :func:`hill_plot`, :func:`gpd_diagnostics_plot`, :func:`return_level_plot`,
  :func:`evt_dashboard`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "GPDFit",
    "evt_dashboard",
    "fit_gpd",
    "gpd_diagnostics_plot",
    "hill_estimates",
    "hill_plot",
    "mean_excess",
    "mean_excess_plot",
    "return_level_plot",
    "suggest_threshold",
    "tail_risk_table",
    "threshold_stability",
    "threshold_stability_plot",
]

_XI_EPS = 1e-8


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _as_losses(data, losses: bool = True) -> np.ndarray:
    """Return a 1-D float array of finite losses (positive = loss)."""
    if isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError("pass a single series of losses/returns, not a frame")
        data = data.iloc[:, 0]
    x = np.asarray(data, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if not losses:
        x = -x
    if x.size < 20:
        raise ValueError(f"need at least 20 finite observations, got {x.size}")
    return x


def _check_prob(name: str, p: float) -> float:
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must lie in (0, 1), got {p}")
    return p


def _resolve_threshold(x: np.ndarray, threshold, quantile: float) -> float:
    if threshold is None:
        return float(np.quantile(x, _check_prob("threshold_quantile", quantile)))
    return float(threshold)


# ---------------------------------------------------------------------------
# GPD likelihood
# ---------------------------------------------------------------------------


def _gpd_nll(xi: float, sigma: float, y: np.ndarray) -> float:
    """Negative log-likelihood of excesses ``y`` (>= 0) under GPD(xi, sigma)."""
    if sigma <= 0 or not np.isfinite(sigma):
        return np.inf
    if abs(xi) < _XI_EPS:
        return y.size * np.log(sigma) + y.sum() / sigma
    z = 1.0 + xi * y / sigma
    if np.any(z <= 0):
        return np.inf
    return y.size * np.log(sigma) + (1.0 + 1.0 / xi) * np.log(z).sum()


def _pwm_start(y: np.ndarray) -> tuple[float, float]:
    """Hosking-Wallis probability-weighted-moment estimates (xi, sigma)."""
    ys = np.sort(y)
    n = ys.size
    b0 = ys.mean()
    b1 = np.sum(ys * (np.arange(n) / (n - 1))) / n if n > 1 else 0.0
    # a1 = E[Y (1 - F(Y))] = b0 - b1
    a0, a1 = b0, b0 - b1
    denom = a0 - 2 * a1
    if denom <= 0:
        return 0.0, float(max(b0, 1e-12))
    xi = 2.0 - a0 / denom
    xi = float(np.clip(xi, -2.0, 0.95))
    sigma = float(max(2 * a0 * a1 / denom, 1e-12))
    return xi, sigma


def _mle(y: np.ndarray) -> tuple[float, float, bool]:
    """Maximum-likelihood (xi, sigma); returns ``converged`` flag."""
    xi0, s0 = _pwm_start(y)
    best = None
    for start in ((xi0, s0), (0.1, y.mean()), (0.0, y.mean())):
        res = optimize.minimize(
            lambda p: min(_gpd_nll(p[0], np.exp(p[1]), y), 1e300),
            x0=[start[0], np.log(max(start[1], 1e-12))],
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000},
        )
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return xi0, s0, False
    xi, sigma = float(best.x[0]), float(np.exp(best.x[1]))
    # MLE is irregular for xi <= -0.5 (boundary); report but flag.
    return xi, sigma, bool(best.success and xi > -0.5)


def _gpd_cov(xi: float, sigma: float, n_u: int) -> np.ndarray:
    """Asymptotic covariance of (xi, sigma) MLE (valid for xi > -0.5)."""
    if xi <= -0.5 or n_u <= 0:
        return np.full((2, 2), np.nan)
    return (
        np.array(
            [
                [(1 + xi) ** 2, -sigma * (1 + xi)],
                [-sigma * (1 + xi), 2 * sigma**2 * (1 + xi)],
            ]
        )
        / n_u
    )


def _tail_factor(p: float, n: int, n_u: int) -> float:
    return (n / n_u) * (1.0 - p)


def _var_from(xi: float, sigma: float, u: float, t: float) -> float:
    if abs(xi) < _XI_EPS:
        return u - sigma * np.log(t)
    return u + sigma / xi * (t ** (-xi) - 1.0)


def _es_from(xi: float, sigma: float, u: float, var: float) -> float:
    if xi >= 1:
        return np.inf
    return (var + sigma - xi * u) / (1.0 - xi)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


@dataclass
class GPDFit:
    """Result of a peaks-over-threshold GPD fit (see :func:`fit_gpd`)."""

    threshold: float
    xi: float
    sigma: float
    xi_se: float
    sigma_se: float
    n: int
    n_exceed: int
    converged: bool
    method: str
    excesses: np.ndarray = field(repr=False)
    losses: np.ndarray = field(repr=False)

    # -- distribution -----------------------------------------------------
    @property
    def exceed_rate(self) -> float:
        """Fraction of observations above the threshold (``N_u / n``)."""
        return self.n_exceed / self.n

    @property
    def upper_endpoint(self) -> float:
        """Finite right endpoint of the loss distribution when ``xi < 0``."""
        return self.threshold - self.sigma / self.xi if self.xi < 0 else np.inf

    @property
    def tail_moments_finite(self) -> int:
        """Number of finite moments of the tail (``floor`` of ``1/xi``)."""
        if self.xi <= 0:
            return np.iinfo(np.int64).max
        k = 1.0 / self.xi
        return int(np.ceil(k) - 1) if float(k).is_integer() else int(np.floor(k))

    def survival(self, x) -> np.ndarray:
        """Tail estimate of ``P(L > x)`` for ``x >= threshold``."""
        x = np.asarray(x, dtype=float)
        y = np.maximum(x - self.threshold, 0.0)
        if abs(self.xi) < _XI_EPS:
            s = np.exp(-y / self.sigma)
        else:
            z = np.maximum(1.0 + self.xi * y / self.sigma, 0.0)
            with np.errstate(divide="ignore"):
                s = z ** (-1.0 / self.xi)
        return self.exceed_rate * s

    def excess_cdf(self, y) -> np.ndarray:
        """GPD cdf of excesses ``y = L - u``."""
        return stats.genpareto.cdf(y, self.xi, loc=0.0, scale=self.sigma)

    def excess_ppf(self, q) -> np.ndarray:
        """GPD quantile of excesses."""
        return stats.genpareto.ppf(q, self.xi, loc=0.0, scale=self.sigma)

    # -- risk measures ----------------------------------------------------
    def _check_level(self, p: float) -> float:
        p = _check_prob("level", p)
        if 1.0 - p > self.exceed_rate * (1 + 1e-9):
            raise ValueError(
                f"level {p} is below the threshold's quantile "
                f"({1 - self.exceed_rate:.4f}); the GPD only models the tail "
                "beyond the threshold - lower the threshold or raise the level"
            )
        return p

    def var(self, p: float = 0.99) -> float:
        """Tail VaR at confidence ``p``."""
        p = self._check_level(p)
        t = _tail_factor(p, self.n, self.n_exceed)
        return float(_var_from(self.xi, self.sigma, self.threshold, t))

    def es(self, p: float = 0.99) -> float:
        """Tail expected shortfall at ``p`` (``inf`` when ``xi >= 1``)."""
        return float(_es_from(self.xi, self.sigma, self.threshold, self.var(p)))

    def return_level(self, m: float) -> float:
        """Loss exceeded on average once every ``m`` observations."""
        if m <= 1:
            raise ValueError("return period m must exceed 1")
        return self.var(1.0 - 1.0 / m)

    def var_ci(self, p: float = 0.99, alpha: float = 0.05, method: str = "profile"):
        """Confidence interval for :meth:`var`.

        ``method="profile"`` (default) inverts the profile likelihood, which is
        asymmetric and much better calibrated far in the tail than the
        ``"delta"`` (Wald) interval, whose lower bound can even fall below the
        threshold.  Returns ``(lo, hi)``; the upper bound may be ``inf`` if
        the likelihood never drops enough (very few exceedances).
        """
        p = self._check_level(p)
        alpha = _check_prob("alpha", alpha)
        var_hat = self.var(p)
        t = _tail_factor(p, self.n, self.n_exceed)
        if method == "delta":
            return self._var_delta_ci(t, var_hat, alpha)
        if method != "profile":
            raise ValueError("method must be 'profile' or 'delta'")
        return self._var_profile_ci(t, var_hat, alpha)

    def _var_delta_ci(self, t: float, var_hat: float, alpha: float):
        xi, s = self.xi, self.sigma
        if abs(xi) < _XI_EPS:
            xi = _XI_EPS
        g_sigma = (t ** (-xi) - 1.0) / xi
        g_xi = -s / xi**2 * (t ** (-xi) - 1.0) - s / xi * t ** (-xi) * np.log(t)
        grad = np.array([g_xi, g_sigma])
        cov = _gpd_cov(self.xi, self.sigma, self.n_exceed)
        se = float(np.sqrt(grad @ cov @ grad))
        z = stats.norm.ppf(1 - alpha / 2)
        return var_hat - z * se, var_hat + z * se

    def _profile_nll(self, var_level: float, t: float) -> float:
        """Min NLL over xi with sigma pinned so that VaR equals ``var_level``."""
        u, y = self.threshold, self.excesses
        d = var_level - u
        if d <= 0:
            return np.inf

        def nll_xi(xi):
            if abs(xi) < _XI_EPS:
                sigma = -d / np.log(t)
            else:
                sigma = d * xi / (t ** (-xi) - 1.0)
            return _gpd_nll(xi, sigma, y)

        grid = np.linspace(-0.49, 1.5, 81)
        vals = np.array([nll_xi(g) for g in grid])
        if not np.isfinite(vals).any():
            return np.inf
        i = int(np.nanargmin(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        res = optimize.minimize_scalar(nll_xi, bounds=(lo, hi), method="bounded")
        return float(min(res.fun, vals[i]))

    def _var_profile_ci(self, t: float, var_hat: float, alpha: float):
        nll_hat = _gpd_nll(self.xi, self.sigma, self.excesses)
        crit = 0.5 * stats.chi2.ppf(1 - alpha, 1)
        u = self.threshold
        span = max(var_hat - u, 1e-12)

        def g(v):
            return self._profile_nll(v, t) - nll_hat - crit

        # lower bound: between threshold and the estimate
        lo_v = u + span * 1e-6
        lo = optimize.brentq(g, lo_v, var_hat, xtol=span * 1e-6) if g(lo_v) > 0 else u
        hi = np.inf
        right = var_hat + span
        for _ in range(40):
            if g(right) > 0:
                hi = optimize.brentq(g, var_hat, right, xtol=span * 1e-6)
                break
            right = var_hat + (right - var_hat) * 2.0
        return float(lo), float(hi)

    # -- diagnostics ------------------------------------------------------
    def goodness_of_fit(self) -> dict:
        """KS and Anderson-Darling statistics of excesses vs the fitted GPD.

        The KS p-value treats the parameters as known, so it is
        conservative (too large); use it as a screen, not a formal test.
        """
        u = np.sort(self.excess_cdf(self.excesses))
        u = np.clip(u, 1e-12, 1 - 1e-12)
        n = u.size
        ks = stats.kstest(self.excesses, lambda y: self.excess_cdf(y))
        i = np.arange(1, n + 1)
        ad = -n - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1])))
        return {
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "anderson_darling": float(ad),
            "n_exceed": int(n),
        }

    def summary(self) -> pd.Series:
        """One-row parameter summary."""
        return pd.Series(
            {
                "threshold": self.threshold,
                "n": self.n,
                "n_exceed": self.n_exceed,
                "exceed_rate": self.exceed_rate,
                "xi": self.xi,
                "xi_se": self.xi_se,
                "sigma": self.sigma,
                "sigma_se": self.sigma_se,
                "converged": self.converged,
                "method": self.method,
            }
        )


def fit_gpd(
    data,
    threshold: float | None = None,
    threshold_quantile: float = 0.9,
    losses: bool = True,
    min_exceed: int = 10,
) -> GPDFit:
    """Fit a GPD to the excesses of ``data`` over a threshold.

    Parameters
    ----------
    data : array-like / Series
        Losses (positive = loss) or returns with ``losses=False``.
    threshold : float, optional
        Threshold ``u``.  Defaults to the ``threshold_quantile`` quantile.
    threshold_quantile : float, default 0.9
        Quantile used when ``threshold`` is not given.
    losses : bool, default True
        ``False`` negates the input (returns -> losses).
    min_exceed : int, default 10
        Minimum number of exceedances required.

    Returns
    -------
    GPDFit
        ``method`` is ``"mle"`` or ``"pwm"`` (fallback when maximum likelihood
        fails or lands at ``xi <= -0.5`` where it is irregular).
    """
    x = _as_losses(data, losses)
    u = _resolve_threshold(x, threshold, threshold_quantile)
    y = x[x > u] - u
    if y.size < min_exceed:
        raise ValueError(
            f"only {y.size} exceedances over threshold {u:.6g} "
            f"(need >= {min_exceed}); lower the threshold"
        )
    xi, sigma, ok = _mle(y)
    method = "mle"
    if not ok:
        xi, sigma = _pwm_start(y)
        method = "pwm"
    cov = _gpd_cov(xi, sigma, y.size)
    return GPDFit(
        threshold=u,
        xi=xi,
        sigma=sigma,
        xi_se=float(np.sqrt(cov[0, 0])),
        sigma_se=float(np.sqrt(cov[1, 1])),
        n=int(x.size),
        n_exceed=int(y.size),
        converged=ok,
        method=method,
        excesses=y,
        losses=x,
    )


# ---------------------------------------------------------------------------
# threshold diagnostics
# ---------------------------------------------------------------------------


def _threshold_grid(x, thresholds, quantiles, min_exceed):
    if thresholds is None:
        q = np.linspace(quantiles[0], quantiles[1], 25)
        thresholds = np.unique(np.quantile(x, q))
    thresholds = np.asarray(thresholds, dtype=float)
    keep = [u for u in thresholds if np.sum(x > u) >= min_exceed]
    if not keep:
        raise ValueError("no threshold leaves enough exceedances")
    return np.array(keep)


def mean_excess(
    data,
    thresholds=None,
    losses: bool = True,
    quantiles: tuple[float, float] = (0.5, 0.99),
    min_exceed: int = 10,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Empirical mean-excess function ``e(u) = E[L - u | L > u]``.

    Above a threshold where the GPD holds, ``e(u)`` is linear in ``u`` with
    slope ``xi / (1 - xi)``: upward = heavy tail, flat = exponential.
    Columns: threshold, mean_excess, lo, hi (normal CI), n_exceed.
    """
    x = _as_losses(data, losses)
    grid = _threshold_grid(x, thresholds, quantiles, min_exceed)
    z = stats.norm.ppf(1 - _check_prob("alpha", alpha) / 2)
    rows = []
    for u in grid:
        y = x[x > u] - u
        se = y.std(ddof=1) / np.sqrt(y.size)
        rows.append((u, y.mean(), y.mean() - z * se, y.mean() + z * se, y.size))
    return pd.DataFrame(
        rows, columns=["threshold", "mean_excess", "lo", "hi", "n_exceed"]
    )


def threshold_stability(
    data,
    thresholds=None,
    losses: bool = True,
    quantiles: tuple[float, float] = (0.5, 0.98),
    min_exceed: int = 15,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """GPD shape and modified scale across thresholds.

    If the GPD holds above ``u0`` then for every ``u > u0`` the shape ``xi``
    is unchanged and the modified scale ``sigma* = sigma - xi * u`` is
    constant.  Columns: threshold, n_exceed, xi, xi_lo, xi_hi, sigma,
    sigma_star, sigma_star_lo, sigma_star_hi, method.
    """
    x = _as_losses(data, losses)
    grid = _threshold_grid(x, thresholds, quantiles, min_exceed)
    z = stats.norm.ppf(1 - _check_prob("alpha", alpha) / 2)
    rows = []
    for u in grid:
        f = fit_gpd(x, threshold=u, min_exceed=min_exceed)
        cov = _gpd_cov(f.xi, f.sigma, f.n_exceed)
        grad = np.array([-u, 1.0])  # d sigma* / d (xi, sigma)
        s_star = f.sigma - f.xi * u
        se_star = float(np.sqrt(grad @ cov @ grad))
        rows.append(
            {
                "threshold": u,
                "n_exceed": f.n_exceed,
                "xi": f.xi,
                "xi_lo": f.xi - z * f.xi_se,
                "xi_hi": f.xi + z * f.xi_se,
                "sigma": f.sigma,
                "sigma_star": s_star,
                "sigma_star_lo": s_star - z * se_star,
                "sigma_star_hi": s_star + z * se_star,
                "method": f.method,
            }
        )
    return pd.DataFrame(rows)


def suggest_threshold(
    data,
    losses: bool = True,
    quantiles: tuple[float, float] = (0.5, 0.98),
    min_exceed: int = 30,
    alpha: float = 0.05,
) -> float:
    """Lowest threshold whose shape estimate is consistent with all higher ones.

    A threshold qualifies when every higher threshold's ``xi`` point estimate
    lies inside its confidence interval (the usual "parameter stability"
    reading, automated).  Lower thresholds use more data (less variance) at
    the cost of bias, so the lowest qualifying one is returned.  Falls back to
    the 90% quantile if none qualifies.  This is a heuristic - always look at
    :func:`threshold_stability_plot` before trusting it.
    """
    x = _as_losses(data, losses)
    table = threshold_stability(
        x, losses=True, quantiles=quantiles, min_exceed=min_exceed, alpha=alpha
    )
    xi = table["xi"].to_numpy()
    lo, hi = table["xi_lo"].to_numpy(), table["xi_hi"].to_numpy()
    for i in range(len(table) - 1):
        later = xi[i + 1 :]
        if np.all((later >= lo[i]) & (later <= hi[i])):
            return float(table["threshold"].iloc[i])
    return float(np.quantile(x, 0.9))


def hill_estimates(
    data,
    k_max: int | None = None,
    losses: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Hill estimator of the tail index across the ``k`` largest losses.

    ``xi_hill(k) = mean(log L_(i)) - log L_(k+1)`` over the ``k`` largest
    positive losses; only meaningful for heavy (``xi > 0``) tails.  Columns:
    k, threshold (the (k+1)-th largest loss), xi, lo, hi, alpha_tail (=1/xi).
    """
    x = _as_losses(data, losses)
    pos = np.sort(x[x > 0])[::-1]
    if pos.size < 12:
        raise ValueError("Hill estimator needs at least 12 positive losses")
    k_max = min(k_max or pos.size - 1, pos.size - 1)
    logs = np.log(pos)
    csum = np.cumsum(logs)
    k = np.arange(2, k_max + 1)
    xi = csum[k - 1] / k - logs[k]
    z = stats.norm.ppf(1 - _check_prob("alpha", alpha) / 2)
    se = xi / np.sqrt(k)
    with np.errstate(divide="ignore"):
        alpha_tail = np.where(xi > 0, 1.0 / xi, np.inf)
    return pd.DataFrame(
        {
            "k": k,
            "threshold": pos[k],
            "xi": xi,
            "lo": xi - z * se,
            "hi": xi + z * se,
            "alpha_tail": alpha_tail,
        }
    )


# ---------------------------------------------------------------------------
# comparison table
# ---------------------------------------------------------------------------


def tail_risk_table(
    data,
    levels=(0.99, 0.995, 0.999),
    fit: GPDFit | None = None,
    losses: bool = True,
    alpha: float = 0.05,
    **fit_kwargs,
) -> pd.DataFrame:
    """VaR and ES by method at several confidence levels.

    Rows are levels; columns compare the EVT (GPD) estimate and its profile
    likelihood CI with the empirical (historical) and normal estimates, plus
    the number of observations actually beyond each empirical VaR.  The gap
    between ``evt_var`` and ``normal_var`` is the fat-tail correction.
    """
    x = _as_losses(data, losses)
    if fit is None:
        fit = fit_gpd(x, **fit_kwargs)
    mu, sd = x.mean(), x.std(ddof=1)
    rows = []
    for p in levels:
        p = _check_prob("level", p)
        evt_var = fit.var(p)
        lo, hi = fit.var_ci(p, alpha=alpha)
        emp_var = float(np.quantile(x, p))
        tail = x[x >= emp_var]
        zq = stats.norm.ppf(p)
        rows.append(
            {
                "level": p,
                "evt_var": evt_var,
                "evt_var_lo": lo,
                "evt_var_hi": hi,
                "evt_es": fit.es(p),
                "empirical_var": emp_var,
                "empirical_es": float(tail.mean()),
                "normal_var": mu + sd * zq,
                "normal_es": mu + sd * stats.norm.pdf(zq) / (1 - p),
                "n_beyond_empirical": int(np.sum(x > emp_var)),
            }
        )
    return pd.DataFrame(rows).set_index("level")


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _qq_panel(fit: GPDFit, ax):
    y = np.sort(fit.excesses)
    pp = (np.arange(1, y.size + 1) - 0.5) / y.size
    q = fit.excess_ppf(pp)
    ax.scatter(q, y, s=10, color="#1f4e79")
    lim = [0, np.nanmax(np.r_[q[np.isfinite(q)], y]) * 1.05]
    ax.plot(lim, lim, color="#c0392b", lw=1)
    ax.set(xlabel="GPD quantile", ylabel="empirical excess", title="QQ plot")
    ax.grid(alpha=0.3)


def _tail_panel(fit: GPDFit, ax):
    xs = np.sort(fit.losses[fit.losses > fit.threshold])
    emp = (fit.n_exceed - np.arange(xs.size)) / fit.n
    ax.scatter(xs, emp, s=10, color="#1f4e79", label="empirical")
    top = xs.max() * 1.5 if xs.max() > 0 else xs.max()
    if fit.xi < 0:
        top = min(top, fit.upper_endpoint)
    g = np.linspace(fit.threshold, top, 200)
    s = fit.survival(g)
    ax.plot(g[s > 0], s[s > 0], color="#c0392b", label="GPD tail")
    if fit.threshold > 0:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_yscale("log")
    ax.set(xlabel="loss", ylabel="P(L > x)", title="Tail of the loss distribution")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)


def mean_excess_plot(
    data,
    losses: bool = True,
    thresholds=None,
    mark_threshold: float | None = None,
    ax=None,
    figsize: tuple[float, float] = (7, 4),
    title: str = "Mean excess plot",
    **kwargs,
):
    """Mean excess ``e(u)`` with CI band; linear-and-rising region = GPD tail."""
    table = mean_excess(data, thresholds=thresholds, losses=losses, **kwargs)
    fig, ax = _get_ax(ax, figsize)
    ax.plot(table["threshold"], table["mean_excess"], "o-", ms=3, color="#1f4e79")
    ax.fill_between(
        table["threshold"], table["lo"], table["hi"], alpha=0.2, color="#1f4e79"
    )
    if mark_threshold is not None:
        ax.axvline(mark_threshold, color="#c0392b", ls="--", lw=1, label="threshold")
        ax.legend(loc="best")
    ax.set_xlabel("threshold u")
    ax.set_ylabel("mean excess E[L - u | L > u]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return fig, ax


def threshold_stability_plot(
    data,
    losses: bool = True,
    thresholds=None,
    mark_threshold: float | None = None,
    axes=None,
    figsize: tuple[float, float] = (8, 6),
    **kwargs,
):
    """Shape ``xi`` and modified scale ``sigma*`` vs threshold, with CIs.

    Choose the lowest threshold above which both are flat (within their CIs).
    """
    table = threshold_stability(data, thresholds=thresholds, losses=losses, **kwargs)
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    else:
        fig = axes[0].figure
    u = table["threshold"]
    for ax, col, label in (
        (axes[0], "xi", "shape xi"),
        (axes[1], "sigma_star", "modified scale sigma - xi*u"),
    ):
        lo = table["xi_lo"] if col == "xi" else table["sigma_star_lo"]
        hi = table["xi_hi"] if col == "xi" else table["sigma_star_hi"]
        ax.errorbar(
            u,
            table[col],
            yerr=[table[col] - lo, hi - table[col]],
            fmt="o",
            ms=3,
            color="#1f4e79",
            ecolor="#9db4cc",
            capsize=2,
        )
        if mark_threshold is not None:
            ax.axvline(mark_threshold, color="#c0392b", ls="--", lw=1)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[1].set_xlabel("threshold u")
    axes[0].set_title("Parameter stability across thresholds")
    return fig, axes


def hill_plot(
    data,
    losses: bool = True,
    k_max: int | None = None,
    ax=None,
    figsize: tuple[float, float] = (7, 4),
    title: str = "Hill plot",
):
    """Hill tail-index estimate vs number of order statistics ``k``."""
    table = hill_estimates(data, k_max=k_max, losses=losses)
    fig, ax = _get_ax(ax, figsize)
    ax.plot(table["k"], table["xi"], color="#1f4e79", lw=1.2)
    ax.fill_between(table["k"], table["lo"], table["hi"], alpha=0.2, color="#1f4e79")
    ax.set_xlabel("k (number of largest losses)")
    ax.set_ylabel("Hill estimate of xi")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return fig, ax


def gpd_diagnostics_plot(
    fit: GPDFit,
    axes=None,
    figsize: tuple[float, float] = (10, 8),
):
    """Four-panel GPD fit check: QQ, PP, excess density, tail survival.

    The tail panel plots empirical ``P(L > x)`` on log-log axes against the
    GPD tail estimate - straight lines indicate a power-law (``xi > 0``) tail.
    """
    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=figsize)
    else:
        fig = np.asarray(axes).ravel()[0].figure
    ax_qq, ax_pp, ax_hist, ax_tail = np.asarray(axes).ravel()[:4]
    _qq_panel(fit, ax_qq)
    y = np.sort(fit.excesses)
    n = y.size
    pp = (np.arange(1, n + 1) - 0.5) / n
    ax_pp.scatter(pp, fit.excess_cdf(y), s=10, color="#1f4e79")
    ax_pp.plot([0, 1], [0, 1], color="#c0392b", lw=1)
    ax_pp.set(xlabel="empirical probability", ylabel="GPD probability", title="PP plot")

    ax_hist.hist(
        y, bins=min(30, max(8, n // 4)), density=True, alpha=0.5, color="#9db4cc"
    )
    grid = np.linspace(0, y.max(), 200)
    ax_hist.plot(
        grid,
        stats.genpareto.pdf(grid, fit.xi, loc=0, scale=fit.sigma),
        color="#c0392b",
    )
    ax_hist.set(
        xlabel="excess over threshold", ylabel="density", title="Excess density"
    )
    _tail_panel(fit, ax_tail)

    for ax in (ax_qq, ax_pp, ax_hist, ax_tail):
        ax.grid(alpha=0.3)
    fig.suptitle(
        f"GPD fit: u={fit.threshold:.4g}, xi={fit.xi:.3f} (se {fit.xi_se:.3f}), "
        f"sigma={fit.sigma:.4g}, N_u={fit.n_exceed}"
    )
    fig.tight_layout()
    return fig, np.asarray(axes)


def return_level_plot(
    fit: GPDFit,
    periods=None,
    alpha: float = 0.05,
    ci: bool = True,
    ax=None,
    figsize: tuple[float, float] = (7, 4),
    title: str = "Return levels",
):
    """Loss exceeded once every ``m`` observations vs ``m`` (log x-axis).

    Empirical points are the sorted exceedances at their plotting positions;
    the band is the profile-likelihood CI.
    """
    if periods is None:
        m_min = 1.0 / fit.exceed_rate * 1.01
        periods = np.geomspace(m_min, max(10 * fit.n, m_min * 10), 25)
    periods = np.asarray(periods, dtype=float)
    levels = np.array([fit.return_level(m) for m in periods])
    fig, ax = _get_ax(ax, figsize)
    ax.plot(periods, levels, color="#c0392b", label="GPD return level")
    if ci:
        bands = np.array([fit.var_ci(1 - 1 / m, alpha=alpha) for m in periods])
        hi = np.where(np.isfinite(bands[:, 1]), bands[:, 1], np.nan)
        ax.fill_between(periods, bands[:, 0], hi, alpha=0.2, color="#c0392b")
    xs = np.sort(fit.losses[fit.losses > fit.threshold])
    emp_m = fit.n / (fit.n_exceed - np.arange(xs.size) - 0.5)
    ax.scatter(emp_m, xs, s=10, color="#1f4e79", label="observed")
    ax.set_xscale("log")
    ax.set_xlabel("return period (observations)")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    return fig, ax


def evt_dashboard(
    data,
    losses: bool = True,
    threshold: float | None = None,
    figsize: tuple[float, float] = (13, 9),
):
    """Mean excess, shape stability, QQ, tail survival and return levels.

    Uses :func:`suggest_threshold` when ``threshold`` is not given.  Returns
    ``(fig, fit)``.
    """
    x = _as_losses(data, losses)
    if threshold is None:
        threshold = suggest_threshold(x)
    fit = fit_gpd(x, threshold=threshold)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3)
    mean_excess_plot(x, mark_threshold=threshold, ax=fig.add_subplot(gs[0, 0]))
    ax_xi = fig.add_subplot(gs[0, 1])
    table = threshold_stability(x)
    ax_xi.errorbar(
        table["threshold"],
        table["xi"],
        yerr=[table["xi"] - table["xi_lo"], table["xi_hi"] - table["xi"]],
        fmt="o",
        ms=3,
        color="#1f4e79",
        ecolor="#9db4cc",
    )
    ax_xi.axvline(threshold, color="#c0392b", ls="--", lw=1)
    ax_xi.axhline(0, color="grey", lw=0.8)
    ax_xi.set(xlabel="threshold u", ylabel="shape xi", title="Shape stability")
    ax_xi.grid(alpha=0.3)
    _qq_panel(fit, fig.add_subplot(gs[0, 2]))
    _tail_panel(fit, fig.add_subplot(gs[1, 0]))
    ax_pp = fig.add_subplot(gs[1, 1])
    ax_pp.axis("off")
    tbl = tail_risk_table(x, fit=fit)
    text = [
        f"threshold u = {fit.threshold:.4g} ({fit.n_exceed}/{fit.n} exceed)",
        f"xi = {fit.xi:.3f} +/- {1.96 * fit.xi_se:.3f}, sigma = {fit.sigma:.4g}",
        "",
        f"{'level':>7} {'EVT VaR':>10} {'normal':>10} {'EVT ES':>10}",
    ]
    for lvl, r in tbl.iterrows():
        text.append(
            f"{lvl:>7.3%} {r['evt_var']:>10.4g} {r['normal_var']:>10.4g} {r['evt_es']:>10.4g}"
        )
    ax_pp.text(0.0, 0.95, "\n".join(text), family="monospace", va="top", fontsize=9)
    ax_pp.set_title("Tail risk summary")
    return_level_plot(fit, ax=fig.add_subplot(gs[1, 2]))
    fig.suptitle("Extreme value (peaks over threshold) tail risk")
    fig.tight_layout()
    return fig, fit
