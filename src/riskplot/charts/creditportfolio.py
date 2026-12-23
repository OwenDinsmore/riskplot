"""Credit portfolio loss under the Vasicek one-factor (ASRF) model.

Every obligor ``i`` defaults when its latent asset value

.. math::  A_i = \\sqrt{\\rho_i}\\,Z + \\sqrt{1-\\rho_i}\\,\\varepsilon_i

falls below :math:`\\Phi^{-1}(PD_i)`, with one systematic factor ``Z`` and
independent idiosyncratic shocks.  Conditional on ``Z = z`` defaults are
independent with probability

.. math::  p_i(z) = \\Phi\\!\\left(\\frac{\\Phi^{-1}(PD_i) - \\sqrt{\\rho_i}\\,z}
           {\\sqrt{1-\\rho_i}}\\right).

The module offers four views of the same model:

* **Large homogeneous portfolio** (:func:`vasicek_cdf`, :func:`vasicek_pdf`,
  :func:`vasicek_quantile`, :func:`vasicek_es`): the closed-form limit
  distribution of the default rate of an infinitely granular portfolio.
  The expected shortfall uses the exact bivariate-normal identity
  ``ES = LGD * Phi2(Phi^-1(PD), Phi^-1(1-alpha); sqrt(rho)) / (1-alpha)``.
* **Finite heterogeneous portfolio** (:func:`simulate_portfolio_loss`): a
  seeded Monte Carlo with per-obligor EAD / PD / LGD / rho, a Gaussian or
  Student-t copula, credit VaR, expected shortfall, economic capital and
  per-obligor ES contributions that add up exactly to the simulated ES.
  Each obligor's infinitely-granular (ASRF) capital is reported alongside,
  so the gap between the simulated VaR and the ASRF VaR measures name
  concentration.
* **Regulatory cross-check** (:func:`basel_irb_capital`): the Basel IRB
  capital requirement ``K`` with the supervisory asset correlation and the
  maturity adjustment, plus risk-weighted assets.
* **Sensitivities** (:func:`correlation_sensitivity`,
  :func:`granularity_curve`): LHP risk as a function of asset correlation,
  and the exact loss quantile of an ``N``-name homogeneous portfolio
  (binomial mixture integrated over ``Z``) converging to the LHP limit.

Losses are expressed in units of EAD (pass dollar exposures to get dollar
losses); the LHP functions work in fractions of portfolio exposure.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "vasicek_cdf",
    "vasicek_pdf",
    "vasicek_quantile",
    "vasicek_es",
    "basel_irb_capital",
    "simulate_portfolio_loss",
    "CreditPortfolioResult",
    "correlation_sensitivity",
    "granularity_curve",
    "loss_distribution_plot",
    "contribution_plot",
    "correlation_sensitivity_plot",
    "granularity_plot",
    "credit_portfolio_dashboard",
]

_norm = stats.norm
# Several public functions take a ``pd`` (probability of default) argument,
# which shadows pandas inside them; they build frames through this alias.
_pandas = pd


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_prob(value, name: str, *, open_upper: bool = False) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    upper_ok = arr < 1 if open_upper else arr <= 1
    if np.any(arr < 0) or np.any(~upper_ok):
        bound = "[0, 1)" if open_upper else "[0, 1]"
        raise ValueError(f"{name} must lie in {bound}")
    return arr


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha (confidence level) must lie strictly between 0 and 1")
    return alpha


def _scalar(arr: np.ndarray):
    return float(arr) if np.ndim(arr) == 0 else arr


# ---------------------------------------------------------------------------
# large homogeneous portfolio (closed form)
# ---------------------------------------------------------------------------


def vasicek_quantile(alpha, pd, rho, lgd: float = 1.0):
    """Quantile of the LHP loss fraction at confidence ``alpha``.

    ``LGD * Phi((Phi^-1(PD) + sqrt(rho) Phi^-1(alpha)) / sqrt(1 - rho))``.
    Arrays broadcast.  ``rho = 0`` gives the deterministic loss ``LGD * PD``.
    """
    a = np.asarray(alpha, dtype=float)
    if np.any((a <= 0) | (a >= 1)):
        raise ValueError("alpha must lie strictly between 0 and 1")
    p = _check_prob(pd, "pd")
    r = _check_prob(rho, "rho", open_upper=True)
    g = _check_prob(lgd, "lgd")
    with np.errstate(divide="ignore", invalid="ignore"):
        x = _norm.cdf((_norm.ppf(p) + np.sqrt(r) * _norm.ppf(a)) / np.sqrt(1 - r))
    return _scalar(g * x)


def vasicek_cdf(x, pd, rho, lgd: float = 1.0):
    """CDF of the LHP loss fraction: ``P(L <= x)`` for ``L = LGD * default rate``.

    ``Phi((sqrt(1 - rho) Phi^-1(x / LGD) - Phi^-1(PD)) / sqrt(rho))``.
    Requires ``0 < rho < 1``; losses at or above ``LGD`` have probability one.
    """
    p = _check_prob(pd, "pd")
    r = _check_prob(rho, "rho", open_upper=True)
    g = _check_prob(lgd, "lgd")
    if np.any(r <= 0):
        raise ValueError(
            "vasicek_cdf needs rho > 0 (rho = 0 is a point mass at LGD*PD)"
        )
    if np.any(g <= 0):
        raise ValueError("lgd must be positive")
    x = np.asarray(x, dtype=float)
    u = np.clip(x / g, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = _norm.cdf((np.sqrt(1 - r) * _norm.ppf(u) - _norm.ppf(p)) / np.sqrt(r))
    out = np.where(u >= 1, 1.0, np.where(u <= 0, 0.0, out))
    return _scalar(out)


def vasicek_pdf(x, pd, rho, lgd: float = 1.0):
    """Density of the LHP loss fraction (``0 < x < LGD``; zero elsewhere)."""
    p = _check_prob(pd, "pd")
    r = _check_prob(rho, "rho", open_upper=True)
    g = _check_prob(lgd, "lgd")
    if np.any(r <= 0):
        raise ValueError(
            "vasicek_pdf needs rho > 0 (rho = 0 is a point mass at LGD*PD)"
        )
    if np.any(g <= 0):
        raise ValueError("lgd must be positive")
    x = np.asarray(x, dtype=float)
    u = x / g
    inside = (u > 0) & (u < 1)
    uc = np.where(inside, u, 0.5)
    q = _norm.ppf(uc)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dens = np.sqrt((1 - r) / r) * np.exp(
            0.5 * q**2 - (np.sqrt(1 - r) * q - _norm.ppf(p)) ** 2 / (2 * r)
        )
    out = np.where(inside, dens / g, 0.0)
    return _scalar(np.nan_to_num(out, nan=0.0, posinf=0.0))


def vasicek_es(alpha, pd, rho, lgd: float = 1.0) -> float:
    """Expected shortfall of the LHP loss fraction at confidence ``alpha``.

    Exact: ``LGD * Phi2(Phi^-1(PD), Phi^-1(1 - alpha); sqrt(rho)) / (1 - alpha)``
    (the tail ``L >= VaR`` is the event ``Z <= Phi^-1(1 - alpha)``).
    Scalar inputs only.
    """
    alpha = _check_alpha(alpha)
    p = float(_check_prob(pd, "pd"))
    r = float(_check_prob(rho, "rho", open_upper=True))
    g = float(_check_prob(lgd, "lgd"))
    if p <= 0:
        return 0.0
    if p >= 1:
        return g
    if r <= 0:
        return g * p
    c, z = _norm.ppf(p), _norm.ppf(1 - alpha)
    s = math.sqrt(r)
    joint = stats.multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, s], [s, 1.0]]).cdf(
        [c, z]
    )
    # Phi2 cannot exceed either marginal; clip numerical noise from the integrator.
    joint = min(float(joint), p, 1 - alpha)
    return g * joint / (1 - alpha)


# ---------------------------------------------------------------------------
# Basel IRB
# ---------------------------------------------------------------------------

_ASSET_CLASSES = ("corporate", "retail_mortgage", "retail_revolving", "retail_other")


def _irb_correlation(pd: np.ndarray, asset_class: str, sales) -> np.ndarray:
    if asset_class == "corporate":
        w = (1 - np.exp(-50 * pd)) / (1 - math.exp(-50))
        r = 0.12 * w + 0.24 * (1 - w)
        if sales is not None:
            s = np.clip(np.asarray(sales, dtype=float), 5.0, 50.0)
            r = r - 0.04 * (1 - (s - 5.0) / 45.0)
        return r
    if asset_class == "retail_mortgage":
        return np.full_like(pd, 0.15)
    if asset_class == "retail_revolving":
        return np.full_like(pd, 0.04)
    w = (1 - np.exp(-35 * pd)) / (1 - math.exp(-35))
    return 0.03 * w + 0.16 * (1 - w)


def basel_irb_capital(
    pd,
    lgd=0.45,
    maturity=2.5,
    ead=1.0,
    *,
    asset_class: str = "corporate",
    sales=None,
    pd_floor: float = 0.0003,
    confidence: float = 0.999,
) -> pd.DataFrame:
    """Basel II/III IRB capital requirement per exposure.

    ``K = [LGD * Phi((Phi^-1(PD) + sqrt(R) Phi^-1(0.999)) / sqrt(1 - R)) - PD * LGD]
    * (1 + (M - 2.5) b) / (1 - 1.5 b)`` with ``b = (0.11852 - 0.05478 ln PD)^2``
    for corporate exposures (no maturity adjustment for retail).  ``R`` is the
    supervisory asset correlation of ``asset_class``; ``sales`` (EUR millions,
    clipped to [5, 50]) applies the SME firm-size reduction to corporates.
    Defaulted exposures (``PD = 1``) get ``K = 0`` here (their capital is
    ``LGD - best-estimate EL``, outside the formula).

    Returns a DataFrame with ``pd`` (floored), ``correlation``,
    ``maturity_adjustment``, ``K``, ``risk_weight`` (``12.5 K``), ``rwa``
    (``12.5 K EAD``) and ``capital`` (``K EAD``).
    """
    if asset_class not in _ASSET_CLASSES:
        raise ValueError(f"asset_class must be one of {_ASSET_CLASSES}")
    p = _check_prob(pd, "pd")
    g = _check_prob(lgd, "lgd")
    m = np.asarray(maturity, dtype=float)
    e = np.asarray(ead, dtype=float)
    if np.any(e < 0) or not np.all(np.isfinite(e)):
        raise ValueError("ead must be finite and non-negative")
    if not np.all(np.isfinite(m)) or np.any(m <= 0):
        raise ValueError("maturity must be positive")
    p, g, m, e = np.broadcast_arrays(np.atleast_1d(p), g, m, e)
    p = np.asarray(p, dtype=float)
    defaulted = p >= 1
    pf = np.where(defaulted, 0.5, np.maximum(p, pd_floor))
    r = _irb_correlation(pf, asset_class, sales)
    cond = _norm.cdf(
        (_norm.ppf(pf) + np.sqrt(r) * _norm.ppf(confidence)) / np.sqrt(1 - r)
    )
    if asset_class == "corporate":
        mc = np.clip(m, 1.0, 5.0)
        b = (0.11852 - 0.05478 * np.log(pf)) ** 2
        ma = (1 + (mc - 2.5) * b) / (1 - 1.5 * b)
    else:
        ma = np.ones_like(pf)
    k = np.where(defaulted, 0.0, g * (cond - pf) * ma)
    return _pandas.DataFrame(
        dict(
            pd=np.where(defaulted, 1.0, pf),
            lgd=g,
            maturity=m,
            ead=e,
            correlation=r,
            maturity_adjustment=ma,
            K=k,
            risk_weight=12.5 * k,
            rwa=12.5 * k * e,
            capital=k * e,
        )
    )


# ---------------------------------------------------------------------------
# finite portfolio Monte Carlo
# ---------------------------------------------------------------------------


def _portfolio_frame(portfolio, ead, pd_, lgd, rho) -> pd.DataFrame:
    if portfolio is not None:
        if not isinstance(portfolio, pd.DataFrame):
            raise TypeError("portfolio must be a DataFrame with ead/pd/lgd/rho columns")
        frame = portfolio.copy()
        missing = [c for c in ("ead", "pd") if c not in frame.columns]
        if missing:
            raise ValueError(f"portfolio is missing columns: {missing}")
        if "lgd" not in frame.columns:
            frame["lgd"] = 0.45 if lgd is None else lgd
        if "rho" not in frame.columns:
            if rho is None:
                raise ValueError("pass rho or include a 'rho' column")
            frame["rho"] = rho
        frame = frame[["ead", "pd", "lgd", "rho"]]
    else:
        if ead is None or pd_ is None or rho is None:
            raise ValueError("pass a portfolio DataFrame or ead, pd and rho")
        e = np.atleast_1d(np.asarray(ead, dtype=float))
        n = e.size
        frame = pd.DataFrame(
            {
                "ead": e,
                "pd": np.broadcast_to(np.asarray(pd_, dtype=float), (n,)),
                "lgd": np.broadcast_to(
                    np.asarray(0.45 if lgd is None else lgd, dtype=float), (n,)
                ),
                "rho": np.broadcast_to(np.asarray(rho, dtype=float), (n,)),
            }
        )
    frame = frame.astype(float)
    if len(frame) == 0:
        raise ValueError("portfolio has no obligors")
    if np.any(frame["ead"] < 0) or not np.all(np.isfinite(frame["ead"])):
        raise ValueError("ead must be finite and non-negative")
    _check_prob(frame["pd"].to_numpy(), "pd")
    _check_prob(frame["lgd"].to_numpy(), "lgd")
    _check_prob(frame["rho"].to_numpy(), "rho", open_upper=True)
    if frame["ead"].sum() <= 0:
        raise ValueError("total ead must be positive")
    return frame


@dataclass
class CreditPortfolioResult:
    """Output of :func:`simulate_portfolio_loss`.

    ``losses`` holds one simulated portfolio loss per scenario.  ``var`` is
    the order statistic at the start of the tail set (the ``k = ceil((1 -
    alpha) n_sims)`` worst scenarios, ties broken by scenario index); ``es``
    is the mean loss over that set, so the per-obligor ``es_contribution``
    column of ``obligors`` sums exactly to ``es``.  ``asrf_var`` is the
    infinitely-granular Gaussian VaR ``sum(EAD LGD p_i(z_alpha))``; the
    ``granularity_gap`` (``var - asrf_var``) is the name-concentration add-on.
    """

    losses: np.ndarray
    alpha: float
    var: float
    es: float
    el: float
    el_analytic: float
    ul: float
    economic_capital: float
    es_capital: float
    asrf_var: float
    es_standard_error: float
    obligors: pd.DataFrame
    copula: str
    dof: float | None
    n_sims: int
    seed: int | None

    @property
    def granularity_gap(self) -> float:
        """Simulated VaR minus the Gaussian ASRF VaR.

        Under the Gaussian copula this is the name-concentration add-on; under
        the t copula it also contains the extra tail dependence.
        """
        return self.var - self.asrf_var

    @property
    def total_ead(self) -> float:
        return float(self.obligors["ead"].sum())

    @property
    def hhi(self) -> float:
        """Herfindahl index of exposure shares (1/N for equal exposures)."""
        s = self.obligors["ead"] / self.total_ead
        return float((s**2).sum())

    @property
    def effective_n(self) -> float:
        return 1.0 / self.hhi

    def summary(self) -> pd.Series:
        return pd.Series(
            {
                "n_obligors": float(len(self.obligors)),
                "effective_n": self.effective_n,
                "total_ead": self.total_ead,
                "alpha": self.alpha,
                "expected_loss": self.el,
                "expected_loss_analytic": self.el_analytic,
                "unexpected_loss": self.ul,
                "var": self.var,
                "es": self.es,
                "es_standard_error": self.es_standard_error,
                "economic_capital": self.economic_capital,
                "es_capital": self.es_capital,
                "asrf_var": self.asrf_var,
                "granularity_gap": self.granularity_gap,
                "n_sims": float(self.n_sims),
            },
            name="credit_portfolio",
        )

    def exceedance_probability(self, loss: float) -> float:
        """Simulated probability that the portfolio loss exceeds ``loss``."""
        return float(np.mean(self.losses > loss))


def _conditional_pd(threshold, sqrt_rho, sqrt_1mr, z, scale):
    # threshold: (n,), z/scale: (m,) -> (m, n)
    return _norm.cdf(
        (threshold[None, :] * scale[:, None] - sqrt_rho[None, :] * z[:, None])
        / sqrt_1mr[None, :]
    )


def simulate_portfolio_loss(
    portfolio: pd.DataFrame | None = None,
    *,
    ead=None,
    pd=None,
    lgd=None,
    rho=None,
    alpha: float = 0.999,
    n_sims: int = 100_000,
    copula: str = "gaussian",
    dof: float = 5.0,
    seed: int | None = 0,
) -> CreditPortfolioResult:
    """Monte Carlo loss distribution of a finite one-factor credit portfolio.

    Parameters
    ----------
    portfolio : DataFrame, optional
        One row per obligor with ``ead`` and ``pd`` columns and optional
        ``lgd`` / ``rho`` columns (the ``lgd`` / ``rho`` arguments fill them
        in when absent).  The index labels the obligors.
    ead, pd, lgd, rho : array-like, optional
        Alternative to ``portfolio``; scalars broadcast.  ``lgd`` defaults to
        0.45.
    alpha : float
        Confidence level for VaR / ES (e.g. 0.999).
    n_sims : int
        Number of scenarios.  ``ceil((1 - alpha) n_sims)`` of them form the
        tail; keep it at 50 or more for a stable ES.
    copula : {"gaussian", "t"}
        ``"t"`` divides every asset value by a common ``sqrt(W / dof)``,
        ``W ~ chi2(dof)``, adding tail dependence; default thresholds use the
        Student-t quantile so each obligor keeps its PD.
    seed : int or None
        Seed for :class:`numpy.random.SeedSequence`; results are reproducible
        for a given seed and portfolio size.

    Each scenario draws the systematic factor, then independent defaults at
    the conditional PDs (exact conditional sampling).  Two passes regenerate
    the same scenarios to accumulate ES contributions without storing the
    full default matrix.
    """
    alpha = _check_alpha(alpha)
    if copula not in ("gaussian", "t"):
        raise ValueError("copula must be 'gaussian' or 't'")
    if copula == "t" and not (dof > 0 and np.isfinite(dof)):
        raise ValueError("dof must be positive")
    n_sims = int(n_sims)
    if n_sims < 2:
        raise ValueError("n_sims must be at least 2")
    frame = _portfolio_frame(portfolio, ead, pd, lgd, rho)

    e = frame["ead"].to_numpy()
    p = frame["pd"].to_numpy()
    g = frame["lgd"].to_numpy()
    r = frame["rho"].to_numpy()
    w = e * g
    sr, s1 = np.sqrt(r), np.sqrt(1 - r)
    with np.errstate(divide="ignore"):
        if copula == "t":
            thr = stats.t.ppf(p, dof)
        else:
            thr = _norm.ppf(p)

    # Scenarios are drawn in blocks (one child random stream each) sized to
    # keep the uniform matrix near 16 MB; the second pass regenerates the
    # tail blocks from the same streams.
    block = max(1, min(4096, 2_000_000 // len(e)))
    n_blocks = math.ceil(n_sims / block)
    children = np.random.SeedSequence(seed).spawn(n_blocks)

    def scenarios(b):
        rng = np.random.default_rng(children[b])
        m = min(block, n_sims - b * block)
        z = rng.standard_normal(m)
        if copula == "t":
            scale = np.sqrt(rng.chisquare(dof, m) / dof)
        else:
            scale = np.ones(m)
        u = rng.random((m, len(e)))
        return z, scale, u

    def defaults(z, scale, u):
        cp = _conditional_pd(thr, sr, s1, z, scale)
        return u < cp

    losses = np.empty(n_sims)
    for b in range(n_blocks):
        z, scale, u = scenarios(b)
        start = b * block
        losses[start : start + len(z)] = defaults(z, scale, u) @ w

    # round first: (1 - 0.95) * 2000 is 100.00000000000009 in floating point
    k = max(1, math.ceil(round((1 - alpha) * n_sims, 9)))
    order = np.argsort(losses, kind="stable")
    tail_idx = order[-k:]
    in_tail = np.zeros(n_sims, dtype=bool)
    in_tail[tail_idx] = True
    var = float(losses[order[-k]])
    es = float(losses[tail_idx].mean())

    contrib = np.zeros(len(e))
    for b in range(n_blocks):
        start = b * block
        m = min(block, n_sims - start)
        mask = in_tail[start : start + m]
        if not mask.any():
            continue
        z, scale, u = scenarios(b)
        d = defaults(z[mask], scale[mask], u[mask])
        contrib += d.sum(axis=0) * w
    contrib /= k

    el = float(losses.mean())
    el_analytic = float(np.sum(w * p))
    z_alpha = _norm.ppf(1 - alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = _norm.cdf((_norm.ppf(p) - sr * z_alpha) / s1)
    asrf_obligor = w * cond
    asrf_var = float(asrf_obligor.sum())
    tail_losses = losses[tail_idx]
    se = float(tail_losses.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan")

    obl = frame.copy()
    obl["el"] = w * p
    obl["es_contribution"] = contrib
    obl["es_share"] = contrib / es if es > 0 else 0.0
    obl["es_capital_contribution"] = contrib - obl["el"]
    obl["asrf_var"] = asrf_obligor
    obl["asrf_capital"] = asrf_obligor - obl["el"]

    return CreditPortfolioResult(
        losses=losses,
        alpha=alpha,
        var=var,
        es=es,
        el=el,
        el_analytic=el_analytic,
        ul=float(losses.std(ddof=1)),
        economic_capital=var - el,
        es_capital=es - el,
        asrf_var=asrf_var,
        es_standard_error=se,
        obligors=obl,
        copula=copula,
        dof=float(dof) if copula == "t" else None,
        n_sims=n_sims,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# sensitivities
# ---------------------------------------------------------------------------


def correlation_sensitivity(
    pd: float,
    rhos: Sequence[float] | None = None,
    *,
    lgd: float = 0.45,
    alpha: float = 0.999,
) -> pd.DataFrame:
    """LHP expected loss, VaR, ES and capital across asset correlations."""
    alpha = _check_alpha(alpha)
    if rhos is None:
        rhos = np.linspace(0.0, 0.5, 26)
    rhos = np.asarray(rhos, dtype=float)
    _check_prob(rhos, "rho", open_upper=True)
    el = float(lgd) * float(pd)
    rows = []
    for r in rhos:
        v = float(vasicek_quantile(alpha, pd, r, lgd))
        s = vasicek_es(alpha, pd, r, lgd)
        rows.append(
            {
                "rho": r,
                "expected_loss": el,
                "var": v,
                "es": s,
                "capital": v - el,
                "es_capital": s - el,
            }
        )
    return _pandas.DataFrame(rows)


def _homogeneous_loss_pmf(
    n: int, pd: float, rho: float, nodes: int = 801
) -> np.ndarray:
    """P(D = k), k = 0..n, for an n-name homogeneous Vasicek portfolio."""
    if rho <= 0:
        return stats.binom.pmf(np.arange(n + 1), n, pd)
    # Gauss-Legendre on [-9, 9] in z, weighted by the normal density.
    x, wts = np.polynomial.legendre.leggauss(nodes)
    z = 9.0 * x
    wz = 9.0 * wts * _norm.pdf(z)
    pz = _norm.cdf((_norm.ppf(pd) - math.sqrt(rho) * z) / math.sqrt(1 - rho))
    k = np.arange(n + 1)
    pmf = (stats.binom.pmf(k[:, None], n, pz[None, :]) * wz[None, :]).sum(axis=1)
    return pmf / pmf.sum()


def granularity_curve(
    pd: float,
    rho: float,
    *,
    lgd: float = 0.45,
    alpha: float = 0.999,
    n_obligors: Sequence[int] = (10, 25, 50, 100, 250, 500, 1000, 2500),
) -> pd.DataFrame:
    """Exact VaR/ES of equal-weight ``N``-name portfolios vs the LHP limit.

    The finite-portfolio default count is a binomial mixture over the
    systematic factor, integrated by Gauss-Legendre quadrature (no
    simulation).  Losses are fractions of total exposure.  ``var`` is the
    smallest loss with ``P(L <= var) >= alpha``; ``es`` is the
    tail-conditional mean with the boundary atom split so exactly
    ``1 - alpha`` probability mass is averaged.
    """
    alpha = _check_alpha(alpha)
    p = float(_check_prob(pd, "pd"))
    r = float(_check_prob(rho, "rho", open_upper=True))
    lhp_var = float(vasicek_quantile(alpha, p, r, lgd))
    lhp_es = vasicek_es(alpha, p, r, lgd)
    rows = []
    for n in n_obligors:
        n = int(n)
        if n < 1:
            raise ValueError("n_obligors must be positive integers")
        pmf = _homogeneous_loss_pmf(n, p, r)
        loss = lgd * np.arange(n + 1) / n
        cdf = np.cumsum(pmf)
        j = int(np.searchsorted(cdf, alpha - 1e-12))
        j = min(j, n)
        var = float(loss[j])
        tail_mass = 1 - alpha
        above = pmf[j + 1 :] @ loss[j + 1 :]
        mass_above = pmf[j + 1 :].sum()
        es = float((above + (tail_mass - mass_above) * var) / tail_mass)
        rows.append(
            {
                "n_obligors": n,
                "var": var,
                "es": es,
                "lhp_var": lhp_var,
                "lhp_es": lhp_es,
                "var_add_on": var - lhp_var,
                "es_add_on": es - lhp_es,
            }
        )
    return _pandas.DataFrame(rows)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def loss_distribution_plot(
    result: CreditPortfolioResult,
    *,
    bins: int = 80,
    log_scale: bool = True,
    show_lhp: bool = True,
    ax=None,
    figsize=(9, 5),
    title: str | None = None,
):
    """Histogram of simulated losses with EL / VaR / ES markers.

    With ``show_lhp`` and a homogeneous-enough portfolio, overlays the LHP
    density at the exposure-weighted PD, LGD and rho for comparison.
    """
    fig, ax = _ax(ax, figsize)
    losses = result.losses
    heights, _, _ = ax.hist(
        losses, bins=bins, density=True, color="#7FA7C9", alpha=0.85, label="Simulated"
    )
    if show_lhp and result.copula == "gaussian":
        o = result.obligors
        tot = o["ead"].sum()
        wts = o["ead"] / tot
        g_bar = float((wts * o["lgd"]).sum())
        if g_bar > 0:
            p_bar = float((wts * o["lgd"] * o["pd"]).sum() / g_bar)
            r_bar = float((wts * o["rho"]).sum())
            if 0 < p_bar < 1 and r_bar > 0:
                xs = np.linspace(max(losses.min(), 1e-9), max(losses.max(), 1e-9), 400)
                dens = vasicek_pdf(xs / tot, p_bar, r_bar, g_bar) / tot
                ax.plot(
                    xs, dens, color="#1f3b57", lw=1.6, label="LHP (avg. parameters)"
                )
    for value, label, color, style in (
        (result.el, "EL", "#2E8B57", "-"),
        (result.var, f"VaR {result.alpha:.1%}", "#E07B00", "--"),
        (result.es, f"ES {result.alpha:.1%}", "#C0392B", "-."),
    ):
        ax.axvline(
            value, color=color, ls=style, lw=1.5, label=f"{label} = {value:,.4g}"
        )
    if log_scale:
        ax.set_yscale("log")
        positive = heights[heights > 0]
        if positive.size:
            # keep the overlay's vanishing ends from stretching the axis
            ax.set_ylim(bottom=positive.min() / 3)
    ax.set_xlabel("Portfolio loss")
    ax.set_ylabel("Density")
    ax.set_title(
        title
        or f"Credit portfolio loss ({result.copula} copula, {result.n_sims:,} sims)"
    )
    ax.legend(fontsize=8)
    return fig, ax


def contribution_plot(
    result: CreditPortfolioResult,
    *,
    top: int = 15,
    ax=None,
    figsize=(9, 6),
    title: str | None = None,
):
    """Stacked bars of each obligor's EL and ES capital contribution, with the
    infinitely granular ASRF capital marked for comparison."""
    fig, ax = _ax(ax, figsize)
    o = result.obligors.sort_values("es_contribution", ascending=False).head(top)
    o = o.iloc[::-1]
    labels = [str(i) for i in o.index]
    y = np.arange(len(o))
    ax.barh(y, o["el"], color="#2E8B57", label="Expected loss")
    ax.barh(
        y,
        o["es_capital_contribution"],
        left=o["el"],
        color="#C0392B",
        alpha=0.8,
        label="ES capital contribution",
    )
    ax.scatter(
        o["el"] + o["asrf_capital"],
        y,
        marker="|",
        s=200,
        color="black",
        label="ASRF (granular) VaR",
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Contribution to expected shortfall")
    ax.set_title(title or f"Top {len(o)} ES contributors (ES = {result.es:,.4g})")
    ax.legend(fontsize=8, loc="lower right")
    return fig, ax


def correlation_sensitivity_plot(
    table: pd.DataFrame,
    *,
    current_rho: float | None = None,
    ax=None,
    figsize=(8, 5),
    title: str | None = None,
):
    """VaR, ES and EL of the LHP against asset correlation."""
    fig, ax = _ax(ax, figsize)
    ax.plot(table["rho"], table["var"], color="#E07B00", lw=2, label="VaR")
    ax.plot(table["rho"], table["es"], color="#C0392B", lw=2, ls="-.", label="ES")
    ax.plot(table["rho"], table["expected_loss"], color="#2E8B57", lw=1.5, label="EL")
    if current_rho is not None:
        ax.axvline(
            current_rho, color="grey", ls=":", lw=1.2, label=f"rho = {current_rho:.2f}"
        )
    ax.set_xlabel("Asset correlation rho")
    ax.set_ylabel("Loss (fraction of exposure)")
    ax.set_title(title or "Correlation sensitivity (large homogeneous portfolio)")
    ax.legend(fontsize=8)
    return fig, ax


def granularity_plot(
    table: pd.DataFrame,
    *,
    ax=None,
    figsize=(8, 5),
    title: str | None = None,
):
    """Finite-portfolio VaR/ES converging to the LHP limit as N grows."""
    fig, ax = _ax(ax, figsize)
    ax.plot(
        table["n_obligors"], table["var"], "o-", color="#E07B00", label="VaR (N names)"
    )
    ax.plot(
        table["n_obligors"], table["es"], "s-", color="#C0392B", label="ES (N names)"
    )
    ax.axhline(
        table["lhp_var"].iloc[0], color="#E07B00", ls="--", lw=1, label="LHP VaR"
    )
    ax.axhline(table["lhp_es"].iloc[0], color="#C0392B", ls=":", lw=1, label="LHP ES")
    ax.set_xscale("log")
    ax.set_xlabel("Number of equal-weight obligors")
    ax.set_ylabel("Loss (fraction of exposure)")
    ax.set_title(title or "Granularity: finite portfolio vs infinitely granular limit")
    ax.legend(fontsize=8)
    return fig, ax


def credit_portfolio_dashboard(
    result: CreditPortfolioResult,
    *,
    sensitivity: pd.DataFrame | None = None,
    granularity: pd.DataFrame | None = None,
    top: int = 12,
    figsize=(14, 10),
):
    """2x2 dashboard: loss distribution, contributions, correlation and
    granularity panels (the latter two computed at the portfolio's
    exposure-weighted PD/LGD/rho when not supplied)."""
    o = result.obligors
    wts = o["ead"] / o["ead"].sum()
    g_bar = float((wts * o["lgd"]).sum()) or 0.45
    p_bar = (
        float((wts * o["lgd"] * o["pd"]).sum() / g_bar)
        if g_bar
        else float(o["pd"].mean())
    )
    r_bar = float((wts * o["rho"]).sum())
    p_bar = min(max(p_bar, 1e-6), 1 - 1e-6)
    if sensitivity is None:
        sensitivity = correlation_sensitivity(p_bar, lgd=g_bar, alpha=result.alpha)
    if granularity is None:
        granularity = granularity_curve(p_bar, r_bar, lgd=g_bar, alpha=result.alpha)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    loss_distribution_plot(result, ax=axes[0, 0])
    contribution_plot(result, top=top, ax=axes[0, 1])
    correlation_sensitivity_plot(sensitivity, current_rho=r_bar, ax=axes[1, 0])
    granularity_plot(granularity, ax=axes[1, 1])
    fig.tight_layout()
    return fig, axes
