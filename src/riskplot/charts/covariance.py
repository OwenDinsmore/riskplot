"""Covariance estimation diagnostics: shrinkage, random-matrix cleaning and
out-of-sample checks.

A sample covariance matrix estimated from ``T`` periods of ``N`` assets is
noisy whenever ``N / T`` is not small: its smallest eigenvalues are biased
down, its largest biased up, and an optimiser fed that matrix piles weight
into the directions that only *look* riskless.  This module estimates the
matrix several ways, shows how much of the spectrum is noise, and checks which
estimator actually delivers the lowest realised risk out of sample.

Conventions
-----------
Inputs are a ``T x N`` table of periodic returns (rows = periods, columns =
assets; a DataFrame keeps asset names).  Rows with any NaN are dropped
(complete cases), so every estimator sees the same sample.  Returns are
demeaned before estimation and second moments use the ``1 / T`` (maximum
likelihood) normalisation that the shrinkage formulas are derived for;
:func:`sample_covariance` also offers ``ddof=1``.

Estimators
----------
- ``"sample"`` - the ML sample covariance ``S``.
- ``"ledoit_wolf"`` - Ledoit & Wolf (2004a) shrinkage towards the scaled
  identity ``mu * I`` (``mu = tr(S) / N``) with the closed-form optimal
  intensity ``min(b^2, d^2) / d^2``.
- ``"constant_correlation"`` - Ledoit & Wolf (2004b, "Honey, I shrunk the
  sample covariance matrix") shrinkage towards the constant-correlation
  target (sample variances, average pairwise correlation).
- ``"oas"`` - Oracle Approximating Shrinkage of Chen, Wiesel, Eldar & Hero
  (2010), eq. 23, towards ``mu * I``.  scikit-learn uses a variant without
  the ``2 / N`` terms; the two agree to ``O(1 / N)``.
- ``"rmt_clip"`` - eigenvalue clipping of the correlation matrix (Laloux,
  Cizeau, Bouchaud & Potters 1999): eigenvalues inside the Marchenko-Pastur
  noise bulk are replaced by their average (trace preserving), the matrix is
  re-normalised to a unit diagonal and rescaled by the sample volatilities.

Random-matrix benchmark
-----------------------
For ``T`` iid observations of ``N`` uncorrelated variables with variance
``s2`` and ``q = N / T``, the eigenvalues of the sample correlation matrix
follow the Marchenko-Pastur law on ``[s2 (1 - sqrt q)^2, s2 (1 + sqrt q)^2]``.
Eigenvalues above the upper edge ``lambda_+`` carry signal (market, sectors);
the rest are indistinguishable from noise.  :func:`eigen_spectrum` fits
``s2`` as the share of total variance *not* explained by the signal
eigenvalues found at ``s2 = 1`` (one step), which is the Laloux et al.
correction for a dominant market mode.  The edge is a heuristic: with
heterogeneous factor loadings the residual bulk is not exactly
Marchenko-Pastur, so a few eigenvalues just above ``lambda_+`` are weak
evidence of extra factors.

Main entry points
-----------------
- :func:`estimate_covariance` - one estimator by name -> :class:`CovarianceEstimate`.
- :func:`covariance_diagnostics` - per-estimator scorecard: shrinkage,
  condition number, eigenvalue range, effective rank, in-sample min-variance
  volatility.
- :func:`eigen_spectrum` - correlation eigenvalues vs the Marchenko-Pastur
  bulk -> :class:`SpectrumResult`.
- :func:`marchenko_pastur_bounds`, :func:`marchenko_pastur_pdf`.
- :func:`min_variance_weights` - fully invested global minimum-variance
  portfolio for a covariance matrix.
- :func:`covariance_backtest` - rolling fit / hold-out evaluation of
  min-variance portfolios built from each estimator: realised vs predicted
  volatility, bias ratio, turnover, and a Newey-West test of the variance
  reduction against the sample estimator -> :class:`CovarianceBacktest`.
- Plots: :func:`eigen_spectrum_plot`, :func:`shrinkage_spectrum_plot`,
  :func:`backtest_volatility_plot`, :func:`covariance_dashboard`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "CovarianceBacktest",
    "CovarianceEstimate",
    "ESTIMATORS",
    "SpectrumResult",
    "backtest_volatility_plot",
    "constant_correlation_shrinkage",
    "covariance_backtest",
    "covariance_dashboard",
    "covariance_diagnostics",
    "eigen_spectrum",
    "eigen_spectrum_plot",
    "estimate_covariance",
    "ledoit_wolf",
    "marchenko_pastur_bounds",
    "marchenko_pastur_pdf",
    "min_variance_weights",
    "oas",
    "rmt_clip",
    "sample_covariance",
    "shrinkage_spectrum_plot",
]

_PALETTE = ["#1f4e79", "#c0392b", "#27ae60", "#8e44ad", "#e67e22", "#16a085"]
_EIG_TOL = 1e-12


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _as_returns(data) -> tuple[np.ndarray, list]:
    """Complete-case ``T x N`` float array plus asset labels."""
    if isinstance(data, pd.Series):
        data = data.to_frame()
    if isinstance(data, pd.DataFrame):
        frame = data.apply(pd.to_numeric, errors="coerce").dropna(how="any")
        names = list(frame.columns)
        x = frame.to_numpy(dtype=float)
    else:
        x = np.asarray(data, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2:
            raise ValueError("returns must be a 2-D table (periods x assets)")
        x = x[np.all(np.isfinite(x), axis=1)]
        names = list(range(x.shape[1]))
    if not np.all(np.isfinite(x)):
        raise ValueError("returns contain infinite values")
    t, n = x.shape
    if n < 2:
        raise ValueError("need at least 2 assets")
    if t < 2:
        raise ValueError("need at least 2 complete periods")
    return x, names


def _demeaned(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=0, keepdims=True)


def _ml_cov(xc: np.ndarray) -> np.ndarray:
    return xc.T @ xc / xc.shape[0]


def _sym(a: np.ndarray) -> np.ndarray:
    return (a + a.T) / 2.0


# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------


@dataclass
class CovarianceEstimate:
    """A covariance estimate and how it was obtained.

    Attributes
    ----------
    covariance:
        ``N x N`` DataFrame indexed by asset.
    method:
        Estimator name.
    shrinkage:
        Weight on the target (``0`` = sample, ``1`` = target); ``NaN`` for
        estimators that are not linear shrinkage.
    target:
        Shrinkage target as a DataFrame (``None`` when not applicable).
    n_obs:
        Complete periods used.
    info:
        Estimator-specific extras (for ``rmt_clip``: ``lambda_plus``,
        ``n_signal``, ``sigma2``).
    """

    covariance: pd.DataFrame
    method: str
    shrinkage: float = float("nan")
    target: pd.DataFrame | None = None
    n_obs: int = 0
    info: dict = field(default_factory=dict)

    @property
    def values(self) -> np.ndarray:
        return self.covariance.to_numpy()

    @property
    def correlation(self) -> pd.DataFrame:
        c = self.values
        sd = np.sqrt(np.clip(np.diag(c), 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = c / np.outer(sd, sd)
        np.fill_diagonal(r, 1.0)
        return pd.DataFrame(
            r, index=self.covariance.index, columns=self.covariance.columns
        )


def _wrap(c, names, method, n_obs, shrinkage=float("nan"), target=None, info=None):
    cov = pd.DataFrame(_sym(c), index=names, columns=names)
    tgt = (
        None
        if target is None
        else pd.DataFrame(_sym(target), index=names, columns=names)
    )
    return CovarianceEstimate(
        cov, method, float(shrinkage), tgt, int(n_obs), dict(info or {})
    )


def sample_covariance(returns, ddof: int = 0) -> CovarianceEstimate:
    """Sample covariance of demeaned returns (``ddof=0``: ``1/T``; ``1``: ``1/(T-1)``)."""
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    x, names = _as_returns(returns)
    xc = _demeaned(x)
    c = xc.T @ xc / (x.shape[0] - ddof)
    return _wrap(c, names, "sample", x.shape[0], shrinkage=0.0)


def ledoit_wolf(returns) -> CovarianceEstimate:
    """Ledoit-Wolf (2004a) optimal shrinkage towards ``mu * I``.

    ``d^2 = ||S - mu I||_F^2``, ``b^2 = min(d^2, T^-2 sum_t ||x_t x_t' - S||_F^2)``
    and the intensity is ``b^2 / d^2``.
    """
    x, names = _as_returns(returns)
    xc = _demeaned(x)
    t, n = xc.shape
    s = _ml_cov(xc)
    mu = np.trace(s) / n
    target = mu * np.eye(n)
    d2 = float(np.sum((s - target) ** 2))
    if d2 <= _EIG_TOL * max(mu * mu, _EIG_TOL):
        return _wrap(s, names, "ledoit_wolf", t, 0.0, target)
    # sum_t ||x_t x_t' - S||^2 = sum_t ||x_t||^4 - T ||S||^2 (since mean x_t x_t' = S)
    row_sq = np.sum(xc**2, axis=1)
    b_bar2 = float((np.sum(row_sq**2) - t * np.sum(s**2)) / t**2)
    b2 = min(max(b_bar2, 0.0), d2)
    delta = b2 / d2
    c = delta * target + (1.0 - delta) * s
    return _wrap(c, names, "ledoit_wolf", t, delta, target)


def constant_correlation_shrinkage(returns) -> CovarianceEstimate:
    """Ledoit-Wolf (2004b) shrinkage towards the constant-correlation target."""
    x, names = _as_returns(returns)
    xc = _demeaned(x)
    t, n = xc.shape
    s = _ml_cov(xc)
    var = np.diag(s).copy()
    if np.any(var <= 0):
        raise ValueError(
            "constant-correlation target needs every asset to have positive variance"
        )
    sd = np.sqrt(var)
    corr = s / np.outer(sd, sd)
    off = ~np.eye(n, dtype=bool)
    r_bar = float(corr[off].mean())
    target = r_bar * np.outer(sd, sd)
    np.fill_diagonal(target, var)

    # pi: asymptotic variance of sqrt(T) * s_ij
    y = xc**2
    pi_mat = (y.T @ y) / t - s**2
    pi_hat = float(pi_mat.sum())
    # rho: covariance of sqrt(T)*f_ij with sqrt(T)*s_ij
    theta = ((xc**3).T @ xc) / t - var[:, None] * s  # theta[i, j] = AsyCov(s_ii, s_ij)
    ratio = np.outer(1.0 / sd, sd)  # ratio[i, j] = sd_j / sd_i
    rho_off = (r_bar / 2.0) * (ratio * theta + ratio.T * theta.T)
    rho_hat = float(np.trace(pi_mat) + rho_off[off].sum())
    gamma = float(np.sum((target - s) ** 2))
    if gamma <= _EIG_TOL * float(np.mean(var)) ** 2:
        delta = 0.0
    else:
        kappa = (pi_hat - rho_hat) / gamma
        delta = float(min(1.0, max(0.0, kappa / t)))
    c = delta * target + (1.0 - delta) * s
    return _wrap(
        c, names, "constant_correlation", t, delta, target, {"mean_correlation": r_bar}
    )


def oas(returns) -> CovarianceEstimate:
    """Oracle Approximating Shrinkage (Chen et al. 2010, eq. 23) towards ``mu * I``."""
    x, names = _as_returns(returns)
    xc = _demeaned(x)
    t, n = xc.shape
    s = _ml_cov(xc)
    tr_s = float(np.trace(s))
    tr_s2 = float(np.sum(s**2))
    mu = tr_s / n
    target = mu * np.eye(n)
    num = (1.0 - 2.0 / n) * tr_s2 + tr_s**2
    den = (t + 1.0 - 2.0 / n) * (tr_s2 - tr_s**2 / n)
    rho = 1.0 if den <= _EIG_TOL * max(tr_s2, _EIG_TOL) else float(min(1.0, num / den))
    c = rho * target + (1.0 - rho) * s
    return _wrap(c, names, "oas", t, rho, target)


# ---------------------------------------------------------------------------
# random-matrix theory
# ---------------------------------------------------------------------------


def _check_q(q: float) -> float:
    q = float(q)
    if not np.isfinite(q) or q <= 0:
        raise ValueError("q = N / T must be positive")
    return q


def marchenko_pastur_bounds(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """Edges ``(lambda_-, lambda_+)`` of the Marchenko-Pastur bulk for ``q = N / T``."""
    q = _check_q(q)
    if sigma2 <= 0:
        raise ValueError("sigma2 must be positive")
    r = np.sqrt(q)
    return float(sigma2 * (1 - r) ** 2), float(sigma2 * (1 + r) ** 2)


def marchenko_pastur_pdf(x, q: float, sigma2: float = 1.0) -> np.ndarray:
    """Density of the continuous part of the Marchenko-Pastur law.

    For ``q > 1`` a point mass ``1 - 1/q`` sits at zero and is *not* included,
    so the density integrates to ``min(1, 1/q)``.
    """
    lo, hi = marchenko_pastur_bounds(q, sigma2)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    inside = (x > lo) & (x < hi)
    xi = x[inside]
    out[inside] = np.sqrt((hi - xi) * (xi - lo)) / (2 * np.pi * sigma2 * q * xi)
    return out


@dataclass
class SpectrumResult:
    """Correlation-matrix eigenvalues against the Marchenko-Pastur noise bulk.

    Attributes
    ----------
    eigenvalues:
        Descending eigenvalues of the sample correlation matrix.
    eigenvectors:
        Matching eigenvectors (columns) as a DataFrame indexed by asset.
    q:
        ``N / T``.
    sigma2:
        Fitted bulk variance (``1`` when ``fit_sigma=False``).
    lambda_minus, lambda_plus:
        Bulk edges at ``sigma2``.
    n_signal:
        Eigenvalues above ``lambda_plus``.
    """

    eigenvalues: np.ndarray
    eigenvectors: pd.DataFrame
    q: float
    sigma2: float
    lambda_minus: float
    lambda_plus: float
    n_obs: int

    @property
    def n_signal(self) -> int:
        return int(np.sum(self.eigenvalues > self.lambda_plus))

    @property
    def signal_share(self) -> float:
        """Share of total variance (trace) in the signal eigenvalues."""
        ev = self.eigenvalues
        return float(ev[ev > self.lambda_plus].sum() / ev.sum())

    def summary(self) -> pd.Series:
        ev = self.eigenvalues
        return pd.Series(
            {
                "n_assets": len(ev),
                "n_obs": self.n_obs,
                "q": self.q,
                "sigma2": self.sigma2,
                "lambda_minus": self.lambda_minus,
                "lambda_plus": self.lambda_plus,
                "lambda_max": float(ev[0]),
                "n_signal": self.n_signal,
                "signal_share": self.signal_share,
                "market_share": float(ev[0] / ev.sum()),
            }
        )


def _corr_from(xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = _ml_cov(xc)
    sd = np.sqrt(np.diag(s))
    if np.any(sd <= 0):
        raise ValueError(
            "every asset needs positive variance for a correlation spectrum"
        )
    return _sym(s / np.outer(sd, sd)), sd


def _fit_sigma2(ev: np.ndarray, q: float) -> float:
    """Laloux et al. bulk variance: share of trace outside the eigenvalues that
    exceed the ``sigma2 = 1`` edge.

    One correction step only.  Iterating ``sigma2 -> edge -> sigma2`` to a
    fixed point is unstable: finite-sample bulk eigenvalues spill slightly
    past the edge (Tracy-Widom fluctuations), each pass reclassifies them as
    signal, and ``sigma2`` collapses towards zero.
    """
    n = len(ev)
    hi = (1 + np.sqrt(q)) ** 2
    return float(max((ev.sum() - ev[ev > hi].sum()) / n, 1e-6))


def eigen_spectrum(returns, fit_sigma: bool = True) -> SpectrumResult:
    """Eigen-decompose the sample correlation matrix and locate the noise bulk."""
    x, names = _as_returns(returns)
    t, n = x.shape
    corr, _ = _corr_from(_demeaned(x))
    ev, vec = np.linalg.eigh(corr)
    order = np.argsort(ev)[::-1]
    ev = np.clip(ev[order], 0.0, None)
    vec = vec[:, order]
    q = n / t
    sigma2 = _fit_sigma2(ev, q) if fit_sigma else 1.0
    lo, hi = marchenko_pastur_bounds(q, sigma2)
    vecs = pd.DataFrame(vec, index=names, columns=[f"pc{i + 1}" for i in range(n)])
    return SpectrumResult(ev, vecs, q, sigma2, lo, hi, t)


def rmt_clip(returns, fit_sigma: bool = True) -> CovarianceEstimate:
    """Clip noise eigenvalues of the correlation matrix to their mean (trace preserving)."""
    x, names = _as_returns(returns)
    t, n = x.shape
    corr, sd = _corr_from(_demeaned(x))
    ev, vec = np.linalg.eigh(corr)
    ev = np.clip(ev, 0.0, None)
    q = n / t
    sigma2 = _fit_sigma2(np.sort(ev)[::-1], q) if fit_sigma else 1.0
    _, hi = marchenko_pastur_bounds(q, sigma2)
    noise = ev <= hi
    cleaned = ev.copy()
    if noise.any():
        cleaned[noise] = ev[noise].mean()
    c = (vec * cleaned) @ vec.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    cov = c * np.outer(sd, sd)
    info = {
        "lambda_plus": hi,
        "sigma2": sigma2,
        "n_signal": int((~noise).sum()),
        "noise_eigenvalue": float(ev[noise].mean()) if noise.any() else float("nan"),
    }
    return _wrap(cov, names, "rmt_clip", t, info=info)


# ---------------------------------------------------------------------------
# registry and diagnostics
# ---------------------------------------------------------------------------

ESTIMATORS: dict[str, Callable[..., CovarianceEstimate]] = {
    "sample": sample_covariance,
    "ledoit_wolf": ledoit_wolf,
    "constant_correlation": constant_correlation_shrinkage,
    "oas": oas,
    "rmt_clip": rmt_clip,
}

DEFAULT_ESTIMATORS = (
    "sample",
    "ledoit_wolf",
    "constant_correlation",
    "oas",
    "rmt_clip",
)


def _resolve(estimators) -> dict[str, Callable]:
    if estimators is None:
        estimators = DEFAULT_ESTIMATORS
    if isinstance(estimators, str):
        estimators = [estimators]
    if isinstance(estimators, Mapping):
        out = {}
        for k, f in estimators.items():
            if isinstance(f, str):
                f = ESTIMATORS[f]
            if not callable(f):
                raise TypeError(f"estimator {k!r} is not callable")
            out[str(k)] = f
        return out
    out = {}
    for name in estimators:
        if name not in ESTIMATORS:
            raise ValueError(
                f"unknown estimator {name!r}; choose from {sorted(ESTIMATORS)}"
            )
        out[name] = ESTIMATORS[name]
    if not out:
        raise ValueError("no estimators given")
    return out


def _cov_array(est) -> np.ndarray:
    if isinstance(est, CovarianceEstimate):
        return est.values
    if isinstance(est, pd.DataFrame):
        return est.to_numpy(dtype=float)
    return np.asarray(est, dtype=float)


def estimate_covariance(
    returns, method: str = "ledoit_wolf", **kwargs
) -> CovarianceEstimate:
    """Estimate a covariance matrix with a named estimator (see :data:`ESTIMATORS`)."""
    if method not in ESTIMATORS:
        raise ValueError(
            f"unknown estimator {method!r}; choose from {sorted(ESTIMATORS)}"
        )
    return ESTIMATORS[method](returns, **kwargs)


def min_variance_weights(cov) -> pd.Series | np.ndarray:
    """Fully invested global minimum-variance weights ``S^-1 1 / 1' S^-1 1``.

    Shorting is allowed.  A singular matrix (``N >= T`` sample covariance) is
    solved with the pseudo-inverse, i.e. the minimum-norm solution, so the
    result is defined but should be read as unreliable.
    """
    c = _cov_array(cov)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("covariance must be square")
    n = c.shape[0]
    ones = np.ones(n)
    ev = np.linalg.eigvalsh(_sym(c))
    if ev.min() > _EIG_TOL * max(ev.max(), _EIG_TOL):
        x = np.linalg.solve(c, ones)
    else:
        x = np.linalg.pinv(_sym(c)) @ ones
    total = x.sum()
    if abs(total) < _EIG_TOL:
        raise ValueError("minimum-variance portfolio is undefined (1' S^-1 1 = 0)")
    w = x / total
    if isinstance(cov, CovarianceEstimate):
        return pd.Series(w, index=cov.covariance.index, name="weight")
    if isinstance(cov, pd.DataFrame):
        return pd.Series(w, index=cov.index, name="weight")
    return w


def _spectrum_stats(c: np.ndarray) -> dict:
    ev = np.clip(np.linalg.eigvalsh(_sym(c)), 0.0, None)
    lo, hi = float(ev.min()), float(ev.max())
    p = ev / ev.sum()
    p = p[p > 0]
    return {
        "lambda_min": lo,
        "lambda_max": hi,
        "condition_number": float(hi / lo) if lo > _EIG_TOL * hi else float("inf"),
        "effective_rank": float(np.exp(-np.sum(p * np.log(p)))),
        "singular": bool(lo <= _EIG_TOL * hi),
    }


def covariance_diagnostics(returns, estimators=None) -> pd.DataFrame:
    """Scorecard with one row per estimator.

    Columns: ``shrinkage``, ``lambda_min``, ``lambda_max``,
    ``condition_number``, ``effective_rank`` (exp of the eigenvalue entropy),
    ``singular``, ``mean_vol`` (average asset volatility), ``mean_corr``
    (average off-diagonal correlation), ``minvar_vol`` (in-sample volatility of
    that estimator's min-variance portfolio *measured on the sample matrix*;
    the sample estimator always wins this in-sample, which is exactly why
    :func:`covariance_backtest` exists) and ``minvar_gross`` (sum of |w|).
    """
    funcs = _resolve(estimators)
    s = sample_covariance(returns).values
    rows = {}
    for name, f in funcs.items():
        est = f(returns)
        c = _cov_array(est)
        row = {"shrinkage": getattr(est, "shrinkage", float("nan"))}
        row.update(_spectrum_stats(c))
        sd = np.sqrt(np.clip(np.diag(c), 0.0, None))
        corr = c / np.outer(sd, sd)
        off = ~np.eye(len(sd), dtype=bool)
        row["mean_vol"] = float(sd.mean())
        row["mean_corr"] = float(corr[off].mean())
        w = np.asarray(min_variance_weights(c), dtype=float)
        row["minvar_vol"] = float(np.sqrt(max(w @ s @ w, 0.0)))
        row["minvar_gross"] = float(np.abs(w).sum())
        rows[name] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "estimator"
    return out


# ---------------------------------------------------------------------------
# out-of-sample backtest
# ---------------------------------------------------------------------------


def _newey_west_tstat(d: np.ndarray, lags: int) -> tuple[float, float]:
    """t-stat and two-sided p-value of mean(d) = 0 with a Bartlett HAC variance."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 3:
        return float("nan"), float("nan")
    dc = d - d.mean()
    lr = float(dc @ dc / n)
    for k in range(1, min(lags, n - 1) + 1):
        w = 1.0 - k / (lags + 1.0)
        lr += 2.0 * w * float(dc[k:] @ dc[:-k] / n)
    if lr <= 0:
        return float("nan"), float("nan")
    tstat = d.mean() / np.sqrt(lr / n)
    return float(tstat), float(2 * stats.norm.sf(abs(tstat)))


@dataclass
class CovarianceBacktest:
    """Rolling out-of-sample evaluation of min-variance portfolios.

    Attributes
    ----------
    returns:
        Out-of-sample portfolio returns, one column per estimator.
    predicted_vol:
        Ex-ante per-period volatility ``sqrt(w' S_hat w)`` at each rebalance.
    weights:
        Dict estimator -> DataFrame of weights (rows = rebalance dates).
    window, horizon:
        Estimation window and holding period, in rows.
    periods_per_year:
        Annualisation factor applied in :meth:`summary` (``None`` = per period).
    baseline:
        Estimator the variance-reduction test compares against.
    """

    returns: pd.DataFrame
    predicted_vol: pd.DataFrame
    weights: dict
    window: int
    horizon: int
    periods_per_year: float | None = None
    baseline: str = "sample"

    def summary(self) -> pd.DataFrame:
        """Realised vs predicted volatility, bias ratio, turnover and a variance test.

        ``bias_ratio`` = realised / mean predicted volatility (``> 1`` means
        the estimator under-forecasts risk, the classic symptom of optimising
        on a noisy sample matrix).  ``var_reduction`` is
        ``1 - var(estimator) / var(baseline)`` and ``p_value`` comes from a
        Newey-West t-test (``horizon - 1`` lags) on the per-period difference
        in squared demeaned returns against the baseline.
        """
        scale = np.sqrt(self.periods_per_year) if self.periods_per_year else 1.0
        r = self.returns
        base = self.baseline if self.baseline in r.columns else None
        rows = {}
        for name in r.columns:
            x = r[name].to_numpy()
            realised = float(np.std(x, ddof=1))
            pred = float(self.predicted_vol[name].mean())
            w = self.weights[name].to_numpy()
            turnover = np.abs(np.diff(w, axis=0)).sum(axis=1)
            row = {
                "realised_vol": realised * scale,
                "predicted_vol": pred * scale,
                "bias_ratio": realised / pred if pred > 0 else float("nan"),
                "mean_turnover": float(turnover.mean()) if len(turnover) else 0.0,
                "mean_gross": float(np.abs(w).sum(axis=1).mean()),
                "max_abs_weight": float(np.abs(w).max()),
            }
            if base is not None and name != base:
                b = r[base].to_numpy()
                row["var_reduction"] = 1.0 - np.var(x, ddof=1) / np.var(b, ddof=1)
                d = (b - b.mean()) ** 2 - (x - x.mean()) ** 2
                row["t_stat"], row["p_value"] = _newey_west_tstat(
                    d, max(self.horizon - 1, 0)
                )
            else:
                row["var_reduction"] = 0.0 if name == base else float("nan")
                row["t_stat"] = row["p_value"] = float("nan")
            rows[name] = row
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "estimator"
        return out

    def best(self) -> str:
        """Estimator with the lowest realised out-of-sample volatility."""
        return str(self.summary()["realised_vol"].idxmin())


def covariance_backtest(
    returns,
    window: int,
    horizon: int = 21,
    estimators=None,
    periods_per_year: float | None = None,
    baseline: str = "sample",
) -> CovarianceBacktest:
    """Fit each estimator on a rolling ``window``, hold its min-variance
    portfolio for the next ``horizon`` rows, repeat.

    Estimation windows never overlap the holding period that follows, so the
    realised returns are genuinely out of sample.  ``estimators`` takes names
    from :data:`ESTIMATORS` or a mapping ``label -> callable(returns)``
    returning a covariance (estimate, DataFrame or array).
    """
    if isinstance(returns, pd.DataFrame):
        frame = returns.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    else:
        x, names = _as_returns(returns)
        frame = pd.DataFrame(x, columns=names)
    window, horizon = int(window), int(horizon)
    if window < 2:
        raise ValueError("window must be at least 2")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if frame.shape[1] < 2:
        raise ValueError("need at least 2 assets")
    if len(frame) < window + horizon:
        raise ValueError(
            f"need at least window + horizon = {window + horizon} complete rows, got {len(frame)}"
        )
    funcs = _resolve(estimators)
    vals = frame.to_numpy(dtype=float)
    idx = frame.index
    oos = {k: [] for k in funcs}
    pred = {k: [] for k in funcs}
    wts = {k: [] for k in funcs}
    oos_idx, reb_idx = [], []
    for start in range(window, len(frame) - horizon + 1, horizon):
        fit = frame.iloc[start - window : start]
        hold = vals[start : start + horizon]
        reb_idx.append(idx[start])
        oos_idx.extend(idx[start : start + horizon])
        for name, f in funcs.items():
            c = _cov_array(f(fit))
            w = np.asarray(min_variance_weights(c), dtype=float)
            wts[name].append(w)
            pred[name].append(float(np.sqrt(max(w @ c @ w, 0.0))))
            oos[name].extend(hold @ w)
    rets = pd.DataFrame(oos, index=pd.Index(oos_idx, name=idx.name))
    pv = pd.DataFrame(pred, index=pd.Index(reb_idx, name=idx.name))
    weights = {
        k: pd.DataFrame(v, index=pv.index, columns=frame.columns)
        for k, v in wts.items()
    }
    return CovarianceBacktest(
        rets, pv, weights, window, horizon, periods_per_year, baseline
    )


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def eigen_spectrum_plot(
    returns_or_spectrum, bins: int | None = None, ax=None, figsize=(9, 5)
):
    """Histogram of correlation eigenvalues with the Marchenko-Pastur density.

    The x-axis runs to ``2 * lambda_+``.  Signal eigenvalues (above
    ``lambda_+``) are drawn as ticks; larger ones (the market mode) are listed
    as "off scale" so they do not flatten the histogram.
    """
    spec = (
        returns_or_spectrum
        if isinstance(returns_or_spectrum, SpectrumResult)
        else eigen_spectrum(returns_or_spectrum)
    )
    fig, ax = _get_ax(ax, figsize)
    ev = spec.eigenvalues
    bulk = ev[ev <= spec.lambda_plus]
    nb = bins or max(10, min(60, len(ev) // 2))
    upper = max(spec.lambda_plus * 1.15, float(bulk.max()) if len(bulk) else 0.0)
    if len(bulk):
        ax.hist(
            bulk,
            bins=nb,
            range=(0, upper),
            density=True,
            color=_PALETTE[0],
            alpha=0.55,
            label=f"bulk eigenvalues (n={len(bulk)})",
        )
    grid = np.linspace(max(spec.lambda_minus, 1e-9), spec.lambda_plus, 400)
    # histogram is normalised over the bulk only, so rescale the MP density
    share = len(bulk) / len(ev) if len(ev) else 1.0
    mass = min(1.0, 1.0 / spec.q)
    dens = marchenko_pastur_pdf(grid, spec.q, spec.sigma2) / max(share, 1e-12) * mass
    ax.plot(
        grid, dens, color=_PALETTE[1], lw=2, label=f"Marchenko-Pastur (q={spec.q:.2f})"
    )
    ax.axvline(spec.lambda_plus, color=_PALETTE[1], ls="--", lw=1)
    ax.text(
        spec.lambda_plus,
        ax.get_ylim()[1] * 0.95,
        r" $\lambda_+$" + f"={spec.lambda_plus:.2f}",
        color=_PALETTE[1],
        va="top",
    )
    sig = ev[ev > spec.lambda_plus]
    xmax = spec.lambda_plus * 2.0
    if len(sig):
        ymax = ax.get_ylim()[1]
        near = sig[sig <= xmax]
        far = sig[sig > xmax]
        ax.vlines(near, 0, ymax * 0.25, color=_PALETTE[2], lw=2)
        ax.plot(
            [], [], color=_PALETTE[2], lw=2, label=f"signal eigenvalues (n={len(sig)})"
        )
        if len(far):
            shown = ", ".join(f"{v:.1f}" for v in far[:4]) + (
                " ..." if len(far) > 4 else ""
            )
            ax.annotate(
                f"off scale: {shown}",
                xy=(1.0, 0.3),
                xycoords="axes fraction",
                ha="right",
                color=_PALETTE[2],
                fontsize=8,
            )
    ax.set_xlim(0, xmax)
    ax.set_xlabel("eigenvalue of the sample correlation matrix")
    ax.set_ylabel("density")
    ax.set_title(
        f"Eigenvalue spectrum: {spec.n_signal} signal factor(s), "
        f"{spec.signal_share:.0%} of variance"
    )
    ax.legend(loc="upper right", fontsize=8)
    return fig, ax


def shrinkage_spectrum_plot(returns, estimators=None, ax=None, figsize=(9, 5)):
    """Sorted eigenvalues of each estimator's covariance on a log scale.

    Shrinkage lifts the smallest eigenvalues the sample matrix underestimates
    and pulls in the largest ones; the legend shows each condition number.
    """
    funcs = _resolve(estimators)
    fig, ax = _get_ax(ax, figsize)
    for i, (name, f) in enumerate(funcs.items()):
        c = _cov_array(f(returns))
        ev = np.sort(np.clip(np.linalg.eigvalsh(_sym(c)), 0.0, None))[::-1]
        st = _spectrum_stats(c)
        cond = (
            "inf"
            if not np.isfinite(st["condition_number"])
            else f"{st['condition_number']:.0f}"
        )
        pos = ev > 0
        ax.plot(
            np.arange(1, len(ev) + 1)[pos],
            ev[pos],
            marker="o",
            ms=3,
            lw=1.5,
            color=_PALETTE[i % len(_PALETTE)],
            label=f"{name} (cond={cond})",
        )
    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("eigenvalue (variance)")
    ax.set_title("Covariance spectrum by estimator")
    ax.legend(fontsize=8)
    return fig, ax


def backtest_volatility_plot(backtest: CovarianceBacktest, ax=None, figsize=(9, 5)):
    """Realised vs predicted out-of-sample volatility per estimator."""
    summ = backtest.summary()
    fig, ax = _get_ax(ax, figsize)
    pos = np.arange(len(summ))
    wbar = 0.38
    ax.bar(
        pos - wbar / 2, summ["realised_vol"], wbar, color=_PALETTE[0], label="realised"
    )
    ax.bar(
        pos + wbar / 2,
        summ["predicted_vol"],
        wbar,
        color=_PALETTE[4],
        label="predicted",
    )
    for p, (_, row) in zip(pos, summ.iterrows()):
        label = f"bias {row['bias_ratio']:.2f}"
        if np.isfinite(row.get("p_value", np.nan)):
            label += f"\nΔvar {row['var_reduction']:+.0%} (p={row['p_value']:.2g})"
        ax.text(
            p,
            max(row["realised_vol"], row["predicted_vol"]) * 1.02,
            label,
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(pos)
    ax.set_xticklabels(summ.index, rotation=20, ha="right")
    unit = "annualised" if backtest.periods_per_year else "per period"
    ax.set_ylabel(f"min-variance portfolio volatility ({unit})")
    ax.set_title(
        f"Out-of-sample min-variance risk (window={backtest.window}, hold={backtest.horizon})"
    )
    ax.set_ylim(
        0, float(summ[["realised_vol", "predicted_vol"]].to_numpy().max()) * 1.25
    )
    ax.legend(fontsize=8)
    return fig, ax


def covariance_dashboard(
    returns,
    window: int | None = None,
    horizon: int = 21,
    estimators=None,
    periods_per_year: float | None = None,
    figsize=(14, 10),
):
    """Spectrum, estimator spectra and (when the sample is long enough) the
    out-of-sample backtest on one figure.  Returns ``(fig, backtest_or_None)``.
    """
    x, _ = _as_returns(returns)
    t, n = x.shape
    if window is None:
        window = max(n + 2, t // 3)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    eigen_spectrum_plot(returns, ax=axes[0, 0])
    shrinkage_spectrum_plot(returns, estimators=estimators, ax=axes[0, 1])
    bt = None
    if t >= window + horizon:
        bt = covariance_backtest(
            returns,
            window,
            horizon,
            estimators=estimators,
            periods_per_year=periods_per_year,
        )
        backtest_volatility_plot(bt, ax=axes[1, 0])
    else:
        axes[1, 0].text(
            0.5, 0.5, "sample too short for a backtest", ha="center", va="center"
        )
        axes[1, 0].set_axis_off()
    diag = covariance_diagnostics(returns, estimators=estimators)
    cols = ["shrinkage", "condition_number", "effective_rank", "minvar_gross"]
    tbl = diag[cols].copy()
    cell = [
        [f"{v:.3g}" if np.isfinite(v) else "-" for v in row] for row in tbl.to_numpy()
    ]
    axes[1, 1].set_axis_off()
    table = axes[1, 1].table(
        cellText=cell, rowLabels=list(tbl.index), colLabels=cols, loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    axes[1, 1].set_title(f"Estimator diagnostics (T={t}, N={n})")
    fig.tight_layout()
    return fig, bt
