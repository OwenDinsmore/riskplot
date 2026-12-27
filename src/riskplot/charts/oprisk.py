"""Operational-risk capital with the loss distribution approach (LDA).

How much could operational losses (fraud, outages, litigation, processing
errors) cost in a bad year, and how sure can we be of that number?  The loss
distribution approach answers with a frequency model for the number of losses
per year, a severity model for the size of each loss, and their compound
(annual aggregate) distribution, whose 99.9% quantile is the classic AMA
capital figure.  This module fits both models from a loss-event table,
computes the compound distribution three independent ways, checks it against
the single-loss approximation, puts a parameter-uncertainty interval on the
capital, aggregates several risk cells under dependence and cross-checks the
result against the Basel III standardised measurement approach (SMA).

Conventions
-----------
Losses are positive amounts.  Banks only record losses above a collection
threshold ``H`` (often 10k or 20k), so the observed sizes are *truncated*:
the severity is fitted with the conditional likelihood ``f(x) / S(H)``
(a naive fit to truncated data understates the tail).  The compound model
covers losses above ``H``: the observed annual frequency is the thinned
frequency of those losses, so frequency x conditional severity is exact for
them, and losses below ``H`` (small by construction) are left out.  The
implied frequency of *all* losses, ``lambda / S(H)``, is reported for the
lognormal.  Years with no recorded loss count as zero; pass ``years`` when the
observation window is longer than the first-to-last loss.

Severity
--------
- ``lognormal``: left-truncated lognormal, maximum likelihood.
- ``spliced``: a lognormal body on ``(H, u]`` (doubly truncated) with a
  generalised Pareto tail above ``u`` (the ``tail_quantile`` of the losses),
  tail weight the empirical exceedance share.  Shape ``xi >= 1`` means an
  infinite mean, ``xi >= 0.5`` an infinite variance.
- ``auto``: whichever has the lower AIC (both are densities on ``(H, inf)``,
  so the likelihoods are comparable).

Frequency
---------
Poisson, or negative binomial (method of moments) when annual counts are
over-dispersed; ``auto`` uses the Poisson dispersion test at 5%.

Compound distribution
---------------------
- Panjer recursion on the discretised severity (exact for the (a, b, 0)
  class, i.e. Poisson and negative binomial, up to discretisation).
- FFT of the probability generating function, with exponential tilting
  (Grubel & Hermesmeier 1999) against wrap-around error.
- Monte Carlo simulation of years, with an exact order-statistic confidence
  interval for the quantile.
- Single-loss approximation (Bocker & Kluppelberg 2005)
  ``VaR_q ~ F^-1(1 - (1 - q) / E[N])`` and its mean-corrected version
  ``+ (E[N] - 1) E[X]`` (Degen 2010), valid for subexponential severities.

Severities are discretised by the mass-preserving rounding method on a grid
of step ``h``; the severity mass beyond the grid is lumped in the last cell
and the compound mass beyond it is reported as ``tail_mass``.

Plots
-----
:func:`severity_fit_plot`, :func:`frequency_plot`, :func:`annual_loss_plot`,
:func:`method_comparison_plot`, :func:`cell_aggregation_plot` and the 2x2
:func:`oprisk_dashboard`.  All return ``(fig, ax)`` (``(fig, axes)`` for the
dashboard).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "AnnualLossDistribution",
    "CellAggregation",
    "FrequencyModel",
    "LDAModel",
    "LognormalSeverity",
    "SplicedSeverity",
    "aggregate_cells",
    "annual_loss_plot",
    "cell_aggregation_plot",
    "compound_fft",
    "compound_panjer",
    "discretize_severity",
    "fit_cells",
    "fit_frequency",
    "fit_lda",
    "fit_lognormal",
    "fit_spliced",
    "frequency_plot",
    "method_comparison_plot",
    "oprisk_dashboard",
    "severity_fit_plot",
    "single_loss_approximation",
    "sma_capital",
]

_TINY = 1e-300


# --------------------------------------------------------------------------
# Severity models
# --------------------------------------------------------------------------


def _ln_sf(x, mu, sigma):
    return stats.lognorm.sf(x, sigma, scale=np.exp(mu))


def _ln_cdf(x, mu, sigma):
    return stats.lognorm.cdf(x, sigma, scale=np.exp(mu))


@dataclass
class LognormalSeverity:
    """Lognormal loss size, conditional on exceeding ``threshold``."""

    mu: float
    sigma: float
    threshold: float = 0.0
    name: str = field(default="lognormal", init=False)
    n_params: int = field(default=2, init=False)

    @property
    def _s_h(self) -> float:
        return float(_ln_sf(self.threshold, self.mu, self.sigma))

    def sf(self, x):
        x = np.maximum(np.asarray(x, float), self.threshold)
        return _ln_sf(x, self.mu, self.sigma) / self._s_h

    def cdf(self, x):
        return 1.0 - self.sf(x)

    def ppf(self, q):
        q = np.asarray(q, float)
        return stats.lognorm.isf(
            self._s_h * (1.0 - q), self.sigma, scale=np.exp(self.mu)
        )

    def logpdf(self, x):
        x = np.asarray(x, float)
        return stats.lognorm.logpdf(x, self.sigma, scale=np.exp(self.mu)) - np.log(
            self._s_h
        )

    def rvs(self, n, rng):
        return self.ppf(rng.uniform(size=int(n)))

    @property
    def mean(self) -> float:
        m, s = self.mu, self.sigma
        if self.threshold <= 0:
            return float(np.exp(m + s * s / 2))
        z = (m + s * s - np.log(self.threshold)) / s
        return float(np.exp(m + s * s / 2) * stats.norm.cdf(z) / self._s_h)

    @property
    def untruncated_share(self) -> float:
        """P(X > threshold) under the full lognormal: share of all losses recorded."""
        return self._s_h

    def params(self) -> dict:
        return {"mu": self.mu, "sigma": self.sigma}


@dataclass
class SplicedSeverity:
    """Lognormal body on ``(threshold, u]`` with a GPD tail above ``u``."""

    mu: float
    sigma: float
    u: float
    p_tail: float
    xi: float
    beta: float
    threshold: float = 0.0
    name: str = field(default="spliced", init=False)
    n_params: int = field(default=5, init=False)

    @property
    def _body_mass(self) -> float:
        return float(
            _ln_cdf(self.u, self.mu, self.sigma)
            - _ln_cdf(self.threshold, self.mu, self.sigma)
        )

    def sf(self, x):
        x = np.asarray(x, float)
        fh = _ln_cdf(self.threshold, self.mu, self.sigma)
        body = 1.0 - (1.0 - self.p_tail) * (
            np.clip(_ln_cdf(np.minimum(x, self.u), self.mu, self.sigma) - fh, 0, None)
            / self._body_mass
        )
        tail = self.p_tail * stats.genpareto.sf(
            np.maximum(x - self.u, 0.0), self.xi, scale=self.beta
        )
        out = np.where(x > self.u, tail, body)
        return np.where(x <= self.threshold, 1.0, out)

    def cdf(self, x):
        return 1.0 - self.sf(x)

    def ppf(self, q):
        q = np.asarray(q, float)
        fh = _ln_cdf(self.threshold, self.mu, self.sigma)
        qb = np.clip(q / (1.0 - self.p_tail), 0.0, 1.0)
        body = stats.lognorm.ppf(
            fh + qb * self._body_mass, self.sigma, scale=np.exp(self.mu)
        )
        tail_p = np.clip((1.0 - q) / self.p_tail, 0.0, 1.0)
        tail = self.u + stats.genpareto.isf(tail_p, self.xi, scale=self.beta)
        return np.where(q > 1.0 - self.p_tail, tail, np.minimum(body, self.u))

    def logpdf(self, x):
        x = np.asarray(x, float)
        body = (
            np.log(1.0 - self.p_tail)
            + stats.lognorm.logpdf(x, self.sigma, scale=np.exp(self.mu))
            - np.log(self._body_mass)
        )
        tail = np.log(self.p_tail) + stats.genpareto.logpdf(
            np.maximum(x - self.u, 0.0), self.xi, scale=self.beta
        )
        return np.where(x > self.u, tail, body)

    def rvs(self, n, rng):
        return self.ppf(rng.uniform(size=int(n)))

    @property
    def mean(self) -> float:
        if self.xi >= 1:
            return float("inf")
        m, s = self.mu, self.sigma
        lo = (
            -np.inf if self.threshold <= 0 else (np.log(self.threshold) - m - s * s) / s
        )
        hi = (np.log(self.u) - m - s * s) / s
        body_mean = (
            np.exp(m + s * s / 2)
            * (stats.norm.cdf(hi) - stats.norm.cdf(lo))
            / self._body_mass
        )
        tail_mean = self.u + self.beta / (1.0 - self.xi)
        return float((1.0 - self.p_tail) * body_mean + self.p_tail * tail_mean)

    def params(self) -> dict:
        return {
            "mu": self.mu,
            "sigma": self.sigma,
            "u": self.u,
            "p_tail": self.p_tail,
            "xi": self.xi,
            "beta": self.beta,
        }


def _check_losses(losses, threshold):
    x = np.asarray(losses, float).ravel()
    if x.size == 0:
        raise ValueError("no losses to fit")
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError("losses must be finite and positive")
    if threshold < 0:
        raise ValueError("threshold must be >= 0")
    if np.any(x <= threshold):
        raise ValueError("all losses must exceed the collection threshold")
    return x


def _fit_trunc_lognormal(lx, lo, hi):
    """MLE of lognormal on log-losses ``lx`` truncated to (lo, hi) (logs, may be +-inf)."""
    m0, s0 = float(lx.mean()), float(max(lx.std(), 0.1))

    def nll(p):
        m, s = p[0], np.exp(p[1])
        mass = stats.norm.cdf((hi - m) / s) - stats.norm.cdf((lo - m) / s)
        if mass <= _TINY:
            return 1e300
        return -(np.sum(stats.norm.logpdf(lx, m, s)) - lx.size * np.log(mass))

    span = max(float(lx.max() - lx.min()), 1.0)
    bounds = [(m0 - 10 * span, m0 + 2 * span), (np.log(0.02), np.log(20.0))]
    res = optimize.minimize(nll, [m0, np.log(s0)], method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), float(np.exp(res.x[1])), -float(res.fun)


def fit_lognormal(losses, threshold: float = 0.0) -> LognormalSeverity:
    """Left-truncated lognormal maximum likelihood fit."""
    x = _check_losses(losses, threshold)
    if x.size < 5:
        raise ValueError("need at least 5 losses to fit a severity")
    lo = np.log(threshold) if threshold > 0 else -np.inf
    m, s, _ = _fit_trunc_lognormal(np.log(x), lo, np.inf)
    return LognormalSeverity(m, s, float(threshold))


def _fit_gpd(excess):
    """GPD MLE on excesses (location 0), xi bounded to [-0.5, 3]."""
    excess = np.asarray(excess, float)
    mean = float(excess.mean())

    def nll(p):
        xi, beta = p[0], np.exp(p[1])
        lp = stats.genpareto.logpdf(excess, xi, scale=beta)
        if not np.all(np.isfinite(lp)):
            return 1e300
        return -float(lp.sum())

    best = None
    for xi0 in (0.1, 0.5, 1.0):
        beta0 = max(mean * (1 - min(xi0, 0.9)), 1e-12)
        r = optimize.minimize(
            nll,
            [xi0, np.log(beta0)],
            method="L-BFGS-B",
            bounds=[(-0.5, 3.0), (None, None)],
        )
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(np.exp(best.x[1]))


def fit_spliced(
    losses, threshold: float = 0.0, tail_quantile: float = 0.9, min_tail: int = 20
) -> SplicedSeverity:
    """Lognormal body + GPD tail above the ``tail_quantile`` of the losses."""
    x = _check_losses(losses, threshold)
    if not 0 < tail_quantile < 1:
        raise ValueError("tail_quantile must be in (0, 1)")
    u = float(np.quantile(x, tail_quantile))
    tail = x[x > u]
    body = x[x <= u]
    if tail.size < min_tail:
        raise ValueError(
            f"only {tail.size} losses above the splice point; need {min_tail} (lower tail_quantile)"
        )
    if body.size < 5:
        raise ValueError("too few body losses below the splice point")
    lo = np.log(threshold) if threshold > 0 else -np.inf
    m, s, _ = _fit_trunc_lognormal(np.log(body), lo, np.log(u))
    xi, beta = _fit_gpd(tail - u)
    return SplicedSeverity(m, s, u, tail.size / x.size, xi, beta, float(threshold))


def _aic(sev, x):
    return 2 * sev.n_params - 2 * float(np.sum(sev.logpdf(x)))


# --------------------------------------------------------------------------
# Frequency
# --------------------------------------------------------------------------


@dataclass
class FrequencyModel:
    """Poisson(``mean``) or negative binomial(``r``, ``beta``) annual count (mean ``r * beta``)."""

    family: str
    mean: float
    r: float = float("nan")
    beta: float = float("nan")
    dispersion_p: float = float("nan")

    @property
    def variance(self) -> float:
        return self.mean if self.family == "poisson" else self.mean * (1 + self.beta)

    def pgf(self, z):
        if self.family == "poisson":
            return np.exp(self.mean * (z - 1.0))
        return (1.0 - self.beta * (z - 1.0)) ** (-self.r)

    def panjer_ab(self):
        if self.family == "poisson":
            return 0.0, self.mean
        a = self.beta / (1 + self.beta)
        return a, (self.r - 1) * a

    def rvs(self, n, rng):
        if self.family == "poisson":
            return rng.poisson(self.mean, size=int(n))
        return rng.negative_binomial(self.r, 1.0 / (1.0 + self.beta), size=int(n))


def fit_frequency(counts, family: str = "auto", alpha: float = 0.05) -> FrequencyModel:
    """Fit annual loss counts; ``auto`` picks NB when the dispersion test rejects Poisson."""
    c = np.asarray(counts, float).ravel()
    if c.size < 2:
        raise ValueError("need at least two years of counts")
    if np.any(c < 0) or not np.all(np.isfinite(c)):
        raise ValueError("counts must be finite and non-negative")
    m, v = float(c.mean()), float(c.var(ddof=1))
    if m <= 0:
        raise ValueError("no losses observed")
    disp = float(np.sum((c - m) ** 2) / m)
    p = float(stats.chi2.sf(disp, c.size - 1))
    if family not in ("auto", "poisson", "negbin"):
        raise ValueError("family must be 'auto', 'poisson' or 'negbin'")
    use_nb = family == "negbin" or (family == "auto" and p < alpha and v > m)
    if use_nb:
        if v <= m:
            warnings.warn(
                "counts are not over-dispersed; negative binomial degenerates to Poisson",
                stacklevel=2,
            )
            return FrequencyModel("poisson", m, dispersion_p=p)
        beta = (v - m) / m
        return FrequencyModel("negbin", m, r=m / beta, beta=beta, dispersion_p=p)
    return FrequencyModel("poisson", m, dispersion_p=p)


# --------------------------------------------------------------------------
# Compound distribution
# --------------------------------------------------------------------------


def discretize_severity(sev, h: float, n: int) -> np.ndarray:
    """Rounding (mass-preserving) discretisation on ``0, h, ..., (n-1)h``; tail lumped in the last cell."""
    if h <= 0 or n < 2:
        raise ValueError("need h > 0 and n >= 2")
    edges = (np.arange(n) - 0.5) * h
    edges[0] = 0.0
    s = sev.sf(edges)
    f = np.empty(n)
    f[:-1] = s[:-1] - s[1:]
    f[-1] = s[-1]
    f[0] += 1.0 - s[0]
    return np.clip(f, 0.0, None)


def compound_panjer(freq: FrequencyModel, f: np.ndarray) -> np.ndarray:
    """Panjer recursion for an (a, b, 0) frequency and a discrete severity pmf ``f``."""
    f = np.asarray(f, float)
    a, b = freq.panjer_ab()
    f0 = f[0]
    g0 = float(freq.pgf(f0))
    if g0 <= 0 or not np.isfinite(g0):
        raise FloatingPointError(
            "P(S=0) underflows; use the FFT method for this frequency"
        )
    n = f.size
    g = np.zeros(n)
    g[0] = g0
    j = np.arange(n, dtype=float)
    jf = j * f
    denom = 1.0 - a * f0
    for k in range(1, n):
        rev = g[k - 1 :: -1]
        g[k] = (
            a * np.dot(f[1 : k + 1], rev) + (b / k) * np.dot(jf[1 : k + 1], rev)
        ) / denom
    return g


def compound_fft(
    freq: FrequencyModel, f: np.ndarray, pad: int = 2, tilt: float = 20.0
) -> np.ndarray:
    """Compound pmf on the same grid via the PGF and an exponentially tilted FFT."""
    f = np.asarray(f, float)
    n = f.size
    m = n * max(int(pad), 1)
    theta = tilt / m
    ft = np.zeros(m)
    ft[:n] = f * np.exp(-theta * np.arange(n))
    gt = np.real(np.fft.ifft(freq.pgf(np.fft.fft(ft))))
    g = gt[:n] * np.exp(theta * np.arange(n))
    return np.clip(g, 0.0, None)


@dataclass
class AnnualLossDistribution:
    """Annual aggregate loss, either a pmf on a grid or Monte Carlo samples."""

    method: str
    h: float = float("nan")
    pmf: np.ndarray | None = None
    samples: np.ndarray | None = None

    @property
    def grid(self) -> np.ndarray:
        return np.arange(self.pmf.size) * self.h

    @property
    def tail_mass(self) -> float:
        """Probability beyond the grid (0 for Monte Carlo)."""
        return 0.0 if self.pmf is None else float(max(1.0 - self.pmf.sum(), 0.0))

    def quantile(self, q: float) -> float:
        if self.samples is not None:
            return float(np.quantile(self.samples, q, method="inverted_cdf"))
        cdf = np.cumsum(self.pmf)
        k = int(np.searchsorted(cdf, q - 1e-12))
        if k >= cdf.size:
            warnings.warn("quantile lies beyond the grid; widen the span", stacklevel=2)
            return float("nan")
        return float(k * self.h)

    def quantile_ci(self, q: float, level: float = 0.95):
        """Exact order-statistic interval for a Monte Carlo quantile (``None`` on a grid)."""
        if self.samples is None:
            return None
        s = np.sort(self.samples)
        n = s.size
        lo = int(stats.binom.ppf((1 - level) / 2, n, q))
        hi = int(stats.binom.ppf((1 + level) / 2, n, q)) + 1
        return float(s[max(lo - 1, 0)]), float(s[min(hi - 1, n - 1)])

    @property
    def mean(self) -> float:
        if self.samples is not None:
            return float(self.samples.mean())
        return float(np.dot(self.grid, self.pmf))

    def expected_shortfall(self, q: float) -> float:
        """Tail mean beyond the q-quantile (grid versions understate it by ``tail_mass``)."""
        var = self.quantile(q)
        if self.samples is not None:
            s = self.samples
            return float(
                (s[s > var].sum() + var * ((s <= var).mean() * s.size - q * s.size))
                / ((1 - q) * s.size)
            )
        x, p = self.grid, self.pmf
        above = x > var
        return float(
            (np.dot(x[above], p[above]) + var * (p[~above].sum() - q)) / (1 - q)
        )

    def sf(self, x):
        x = np.asarray(x, float)
        if self.samples is not None:
            s = np.sort(self.samples)
            return 1.0 - np.searchsorted(s, x, side="right") / s.size
        cdf = np.cumsum(self.pmf)
        idx = np.clip(np.floor(x / self.h + 1e-9).astype(int), 0, cdf.size - 1)
        return 1.0 - cdf[idx]


def single_loss_approximation(sev, freq: FrequencyModel, q: float = 0.999) -> dict:
    """Bocker-Kluppelberg single-loss VaR and Degen's mean-corrected version."""
    lam = freq.mean
    p = 1.0 - (1.0 - q) / lam
    if p <= 0:
        raise ValueError(
            "expected count too small for the single-loss approximation at this level"
        )
    sla = float(sev.ppf(p))
    mean = sev.mean
    corrected = sla + (lam - 1) * mean if np.isfinite(mean) else float("nan")
    return {"sla": sla, "sla_corrected": corrected}


def _monte_carlo(sev, freq, n_years, rng):
    counts = freq.rvs(n_years, rng)
    total = int(counts.sum())
    draws = sev.rvs(total, rng)
    year = np.repeat(np.arange(n_years), counts)
    return np.bincount(year, weights=draws, minlength=n_years)


# --------------------------------------------------------------------------
# LDA model
# --------------------------------------------------------------------------


def _prepare_events(losses, years, amount_col, year_col):
    if isinstance(losses, pd.DataFrame):
        if amount_col not in losses or year_col not in losses:
            raise KeyError(
                f"losses frame needs columns {amount_col!r} and {year_col!r}"
            )
        amt = losses[amount_col].to_numpy(float)
        yr = losses[year_col].to_numpy()
    else:
        raise TypeError("losses must be a DataFrame with year and amount columns")
    if years is None:
        yr_int = yr.astype(int)
        years = np.arange(yr_int.min(), yr_int.max() + 1)
    years = np.asarray(list(years))
    if np.any(~np.isin(yr, years)):
        raise ValueError("some losses fall outside the observation years")
    counts = pd.Series(yr).value_counts().reindex(years, fill_value=0).to_numpy()
    return amt, yr, years, counts


@dataclass
class LDAModel:
    """Fitted frequency x severity model for one risk cell."""

    severity: LognormalSeverity | SplicedSeverity
    frequency: FrequencyModel
    losses: np.ndarray
    counts: np.ndarray
    years: np.ndarray
    threshold: float
    aic: dict = field(default_factory=dict)
    name: str = "cell"
    _severity_choice: str = "auto"
    _frequency_choice: str = "auto"
    _tail_quantile: float = 0.9

    def _grid(self, q, n, span=None):
        if span is None:
            sla = single_loss_approximation(self.severity, self.frequency, q)
            base = (
                sla["sla_corrected"]
                if np.isfinite(sla["sla_corrected"])
                else sla["sla"]
            )
            base = max(base, sla["sla"])
            span = 4.0 * base
        return span / n

    def annual_loss(
        self,
        method: str = "fft",
        q: float = 0.999,
        n: int | None = None,
        span: float | None = None,
        n_sim: int = 200_000,
        seed=None,
    ) -> AnnualLossDistribution:
        """Compound annual loss by ``fft``, ``panjer`` or ``mc`` (Monte Carlo years)."""
        if method == "mc":
            rng = np.random.default_rng(seed)
            return AnnualLossDistribution(
                "mc", samples=_monte_carlo(self.severity, self.frequency, n_sim, rng)
            )
        if method not in ("fft", "panjer"):
            raise ValueError("method must be 'fft', 'panjer' or 'mc'")
        if n is None:
            n = 2**15 if method == "fft" else 2**13
        h = self._grid(q, n, span)
        f = discretize_severity(self.severity, h, n)
        g = (
            compound_fft(self.frequency, f)
            if method == "fft"
            else compound_panjer(self.frequency, f)
        )
        return AnnualLossDistribution(method, h=h, pmf=g)

    def capital(
        self,
        q: float = 0.999,
        method: str = "fft",
        n_boot: int = 0,
        level: float = 0.95,
        seed=None,
    ) -> dict:
        """EL, VaR_q, unexpected loss (VaR - EL), ES, SLA and an optional bootstrap CI for VaR."""
        dist = self.annual_loss(method, q=q, seed=seed)
        var = dist.quantile(q)
        el = self.frequency.mean * self.severity.mean
        out = {
            "q": q,
            "method": method,
            "expected_loss": el,
            "var": var,
            "unexpected_loss": var - el,
            "expected_shortfall": dist.expected_shortfall(q),
            "tail_mass": dist.tail_mass,
            **single_loss_approximation(self.severity, self.frequency, q),
        }
        if n_boot:
            out.update(self._bootstrap(q, n_boot, level, seed))
        return out

    def _bootstrap(self, q, n_boot, level, seed):
        rng = np.random.default_rng(seed)
        vals, failed = [], 0
        ny = self.years.size
        for _ in range(int(n_boot)):
            counts = self.frequency.rvs(ny, rng)
            if counts.sum() < 10:
                failed += 1
                continue
            x = self.severity.rvs(int(counts.sum()), rng)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sev = _fit_severity(
                        x, self.threshold, self._severity_choice, self._tail_quantile
                    )[0]
                    freq = fit_frequency(counts, self._frequency_choice)
                    m = LDAModel(sev, freq, x, counts, self.years, self.threshold)
                    v = m.annual_loss("fft", q=q, n=2**13).quantile(q)
            except (ValueError, FloatingPointError):
                failed += 1
                continue
            if np.isfinite(v):
                vals.append(v)
            else:
                failed += 1
        vals = np.asarray(vals)
        if vals.size < 2:
            return {
                "var_ci": (float("nan"), float("nan")),
                "boot_failed": failed,
                "boot_var": vals,
            }
        a = (1 - level) / 2
        return {
            "var_ci": (float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))),
            "boot_failed": failed,
            "boot_var": vals,
        }

    def method_comparison(
        self, q: float = 0.999, n_sim: int = 200_000, seed=None
    ) -> pd.DataFrame:
        """VaR_q by Panjer, FFT, Monte Carlo (with CI) and the single-loss approximations."""
        rows = []
        for m in ("panjer", "fft"):
            try:
                d = self.annual_loss(m, q=q)
                rows.append(
                    {"method": m, "var": d.quantile(q), "lo": np.nan, "hi": np.nan}
                )
            except FloatingPointError:
                rows.append({"method": m, "var": np.nan, "lo": np.nan, "hi": np.nan})
        d = self.annual_loss("mc", n_sim=n_sim, seed=seed)
        lo, hi = d.quantile_ci(q)
        rows.append({"method": "mc", "var": d.quantile(q), "lo": lo, "hi": hi})
        sla = single_loss_approximation(self.severity, self.frequency, q)
        rows.append({"method": "sla", "var": sla["sla"], "lo": np.nan, "hi": np.nan})
        rows.append(
            {
                "method": "sla_corrected",
                "var": sla["sla_corrected"],
                "lo": np.nan,
                "hi": np.nan,
            }
        )
        out = pd.DataFrame(rows).set_index("method")
        ref = out.loc["fft", "var"]
        out["vs_fft"] = out["var"] / ref - 1
        return out

    def summary(self, q: float = 0.999) -> dict:
        cap = self.capital(q)
        sev = self.severity
        d = {
            "name": self.name,
            "n_losses": int(self.losses.size),
            "n_years": int(self.years.size),
            "threshold": self.threshold,
            "frequency": self.frequency.family,
            "lambda": self.frequency.mean,
            "dispersion_p": self.frequency.dispersion_p,
            "severity": sev.name,
            **{f"sev_{k}": v for k, v in sev.params().items()},
            "severity_mean": sev.mean,
            "aic": self.aic,
            **{k: v for k, v in cap.items() if k not in ("method",)},
        }
        if isinstance(sev, LognormalSeverity) and self.threshold > 0:
            d["lambda_all_losses"] = self.frequency.mean / sev.untruncated_share
        if isinstance(sev, SplicedSeverity):
            d["infinite_mean"] = sev.xi >= 1
            d["infinite_variance"] = sev.xi >= 0.5
        return d

    def to_markdown(self, q: float = 0.999) -> str:
        s = self.summary(q)
        lines = [
            f"### Operational risk LDA: {self.name}",
            "",
            f"- {s['n_losses']} losses over {s['n_years']} years above threshold {s['threshold']:,.0f}",
            f"- Frequency: {s['frequency']}, mean {s['lambda']:.2f}/yr (dispersion test p={s['dispersion_p']:.3f})",
            f"- Severity: {s['severity']} "
            + ", ".join(f"{k}={v:.4g}" for k, v in self.severity.params().items()),
            f"- Expected loss {s['expected_loss']:,.0f}; VaR {q:.1%} {s['var']:,.0f};"
            f" unexpected loss {s['unexpected_loss']:,.0f}; ES {s['expected_shortfall']:,.0f}",
            f"- Single-loss approximation {s['sla']:,.0f} (mean-corrected {s['sla_corrected']:,.0f})",
        ]
        if s.get("infinite_mean"):
            lines.append(
                "- **GPD tail shape xi >= 1: infinite mean; capital is driven by a handful of losses**"
            )
        return "\n".join(lines)


def _fit_severity(x, threshold, severity, tail_quantile):
    aic = {}
    fits = {}
    if severity in ("auto", "lognormal"):
        fits["lognormal"] = fit_lognormal(x, threshold)
    if severity in ("auto", "spliced"):
        try:
            fits["spliced"] = fit_spliced(x, threshold, tail_quantile)
        except ValueError:
            if severity == "spliced":
                raise
    if not fits:
        raise ValueError("severity must be 'auto', 'lognormal' or 'spliced'")
    for k, v in fits.items():
        aic[k] = _aic(v, x)
    best = min(aic, key=aic.get)
    return fits[best], aic


def fit_lda(
    losses: pd.DataFrame,
    years=None,
    threshold: float = 0.0,
    severity: str = "auto",
    frequency: str = "auto",
    tail_quantile: float = 0.9,
    amount_col: str = "amount",
    year_col: str = "year",
    name: str = "cell",
) -> LDAModel:
    """Fit an LDA model from a loss-event table with ``year`` and ``amount`` columns.

    Losses at or below ``threshold`` are dropped (they were not reliably
    collected); the severity is fitted conditionally on exceeding it.
    """
    amt, yr, years, _ = _prepare_events(losses, years, amount_col, year_col)
    keep = amt > threshold
    n_drop = int((~keep).sum())
    if n_drop:
        warnings.warn(
            f"dropped {n_drop} losses at or below the threshold", stacklevel=2
        )
    amt, yr = amt[keep], yr[keep]
    counts = pd.Series(yr).value_counts().reindex(years, fill_value=0).to_numpy()
    sev, aic = _fit_severity(amt, threshold, severity, tail_quantile)
    freq = fit_frequency(counts, frequency)
    return LDAModel(
        sev,
        freq,
        amt,
        counts,
        years,
        float(threshold),
        aic,
        name,
        _severity_choice=severity,
        _frequency_choice=frequency,
        _tail_quantile=tail_quantile,
    )


def fit_cells(
    losses: pd.DataFrame, cell_col: str = "cell", years=None, **kwargs
) -> dict:
    """Fit one :class:`LDAModel` per risk cell (e.g. business line x event type)."""
    if cell_col not in losses:
        raise KeyError(f"no column {cell_col!r}")
    if years is None:
        y = losses[kwargs.get("year_col", "year")].astype(int)
        years = np.arange(y.min(), y.max() + 1)
    return {
        str(c): fit_lda(g, years=years, name=str(c), **kwargs)
        for c, g in losses.groupby(cell_col, sort=True)
    }


# --------------------------------------------------------------------------
# Aggregation across cells
# --------------------------------------------------------------------------


@dataclass
class CellAggregation:
    """Bank-level capital from several cells under a Gaussian copula."""

    q: float
    standalone: pd.Series
    total_var: float
    comonotonic_var: float
    contributions: pd.Series
    correlation: np.ndarray
    samples: np.ndarray = field(repr=False)

    @property
    def diversification_benefit(self) -> float:
        """1 - diversified VaR / sum of standalone VaRs (negative = VaR not subadditive)."""
        return 1.0 - self.total_var / self.comonotonic_var

    def summary(self) -> dict:
        return {
            "q": self.q,
            "sum_standalone": self.comonotonic_var,
            "diversified": self.total_var,
            "diversification_benefit": self.diversification_benefit,
            "subadditive": self.total_var <= self.comonotonic_var,
        }


def _corr_matrix(correlation, k):
    if correlation is None:
        correlation = 0.0
    if np.isscalar(correlation):
        r = float(correlation)
        if not -1.0 / max(k - 1, 1) <= r <= 1:
            raise ValueError("scalar correlation outside the valid range")
        mat = np.full((k, k), r)
        np.fill_diagonal(mat, 1.0)
    else:
        mat = np.asarray(correlation, float)
        if (
            mat.shape != (k, k)
            or not np.allclose(mat, mat.T)
            or not np.allclose(np.diag(mat), 1)
        ):
            raise ValueError(
                "correlation must be a symmetric k x k matrix with unit diagonal"
            )
    eig = np.linalg.eigvalsh(mat)
    if eig.min() < -1e-10:
        raise ValueError("correlation matrix is not positive semi-definite")
    return mat


def aggregate_cells(
    models: dict,
    q: float = 0.999,
    correlation=0.0,
    n_sim: int = 200_000,
    seed=None,
    window: float = 0.002,
) -> CellAggregation:
    """Aggregate cell annual losses with a Gaussian copula (Iman-Conover reordering).

    ``correlation`` is a scalar (equicorrelation) or a matrix on the copula.
    Standalone VaRs, their sum (the comonotonic / Basel "no dependence
    evidence" total), the diversified total and Euler-style contributions
    ``E[L_i | S near VaR]`` scaled to sum to the total are reported.
    """
    if not models:
        raise ValueError("no cells")
    names = list(models)
    k = len(names)
    mat = _corr_matrix(correlation, k)
    rng = np.random.default_rng(seed)
    cell = np.column_stack(
        [
            np.sort(_monte_carlo(models[c].severity, models[c].frequency, n_sim, rng))
            for c in names
        ]
    )
    w, v = np.linalg.eigh(mat)
    root = v * np.sqrt(np.clip(w, 0, None))
    z = rng.standard_normal((n_sim, k)) @ root.T
    ranks = np.argsort(np.argsort(z, axis=0), axis=0)
    joint = np.take_along_axis(cell, ranks, axis=0)
    total = joint.sum(axis=1)
    standalone = pd.Series(
        [float(np.quantile(cell[:, j], q, method="inverted_cdf")) for j in range(k)],
        index=names,
    )
    tvar = float(np.quantile(total, q, method="inverted_cdf"))
    order = np.argsort(total)
    centre = int(np.ceil(q * n_sim)) - 1
    half = max(int(window * n_sim / 2), 25)
    sel = order[max(centre - half, 0) : min(centre + half + 1, n_sim)]
    contrib = joint[sel].mean(axis=0)
    contrib = pd.Series(contrib / contrib.sum() * tvar, index=names)
    return CellAggregation(
        q, standalone, tvar, float(standalone.sum()), contrib, mat, total
    )


# --------------------------------------------------------------------------
# Basel III standardised measurement approach
# --------------------------------------------------------------------------


def sma_capital(
    business_indicator: float,
    average_annual_loss: float | None = None,
    annual_losses=None,
    bucket_edges=(1e9, 30e9),
    coefficients=(0.12, 0.15, 0.18),
    loss_multiplier: float = 15.0,
    ilm_bucket1_one: bool = True,
    ilm_one: bool = False,
) -> dict:
    """Basel III (OPE25) operational-risk capital = BIC x ILM.

    BIC applies marginal coefficients (12% / 15% / 18% by default) to the
    business indicator across ``bucket_edges`` (EUR 1bn / 30bn; rescale for
    other units).  The loss component is ``loss_multiplier`` times the average
    annual loss (pass it, or the ten-year ``annual_losses``) and
    ``ILM = ln(e - 1 + (LC / BIC) ** 0.8)``.  Bucket-1 banks use ILM = 1 by
    default; ``ilm_one`` sets it to 1 for everyone (a common national choice).
    """
    bi = float(business_indicator)
    if bi < 0:
        raise ValueError("business indicator must be >= 0")
    e1, e2 = bucket_edges
    c1, c2, c3 = coefficients
    bic = (
        c1 * min(bi, e1) + c2 * min(max(bi - e1, 0.0), e2 - e1) + c3 * max(bi - e2, 0.0)
    )
    bucket = 1 if bi <= e1 else (2 if bi <= e2 else 3)
    if average_annual_loss is None and annual_losses is not None:
        average_annual_loss = float(np.mean(np.asarray(annual_losses, float)))
    lc = (
        None
        if average_annual_loss is None
        else loss_multiplier * float(average_annual_loss)
    )
    if ilm_one or (bucket == 1 and ilm_bucket1_one) or lc is None or bic == 0:
        ilm = 1.0
    else:
        ilm = float(np.log(np.e - 1 + (lc / bic) ** 0.8))
    return {
        "bic": bic,
        "bucket": bucket,
        "loss_component": lc,
        "ilm": ilm,
        "capital": bic * ilm,
    }


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def _ax(ax, figsize=(7, 4.5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def severity_fit_plot(model: LDAModel, ax=None, both: bool = True):
    """Log-log empirical survival of the losses against the fitted severities."""
    fig, ax = _ax(ax)
    x = np.sort(model.losses)
    emp = 1.0 - (np.arange(1, x.size + 1) - 0.5) / x.size
    ax.loglog(x, emp, ".", ms=3, color="0.35", label="empirical")
    grid = np.geomspace(
        max(x.min(), model.threshold * 1.0001 or x.min()), x.max() * 3, 300
    )
    fits = {model.severity.name: model.severity}
    if both:
        for alt in ("lognormal", "spliced"):
            if alt not in fits:
                try:
                    fits[alt] = _fit_severity(
                        model.losses, model.threshold, alt, model._tail_quantile
                    )[0]
                except ValueError:
                    pass
    for name, sev in fits.items():
        style = "-" if name == model.severity.name else "--"
        label = f"{name} (AIC {_aic(sev, model.losses):,.0f})"
        ax.loglog(grid, np.clip(sev.sf(grid), 1e-12, None), style, lw=1.6, label=label)
    sp = fits.get("spliced")
    if sp is not None:
        ax.axvline(sp.u, color="0.6", ls=":", lw=1)
        ax.text(sp.u, 1.0 / x.size, f" u, xi={sp.xi:.2f}", fontsize=8, color="0.4")
    ax.set_xlabel("loss size")
    ax.set_ylabel("P(X > x | X > threshold)")
    ax.set_title(f"Severity fit: {model.name}")
    ax.legend(fontsize=8)
    return fig, ax


def frequency_plot(model: LDAModel, ax=None):
    """Annual loss counts with the fitted mean and a 90% band."""
    fig, ax = _ax(ax)
    ax.bar(model.years.astype(str), model.counts, color="#4c72b0", alpha=0.8, zorder=2)
    fq = model.frequency
    if fq.family == "poisson":
        lo, hi = stats.poisson.ppf([0.05, 0.95], fq.mean)
    else:
        lo, hi = stats.nbinom.ppf([0.05, 0.95], fq.r, 1 / (1 + fq.beta))
    ax.axhline(fq.mean, color="k", lw=1.2, label=f"{fq.family} mean {fq.mean:.1f}")
    ax.axhspan(lo, hi, color="0.85", alpha=0.6, label="90% band", zorder=0)
    ax.set_ylabel("losses per year")
    ax.set_title(f"Frequency: {model.name} (dispersion p={fq.dispersion_p:.2f})")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    return fig, ax


def annual_loss_plot(
    model: LDAModel,
    q: float = 0.999,
    dist: AnnualLossDistribution | None = None,
    ax=None,
):
    """Exceedance curve of the annual loss with EL, VaR and SLA marked."""
    fig, ax = _ax(ax)
    dist = dist or model.annual_loss("fft", q=q)
    if dist.pmf is not None:
        x, s = dist.grid, 1.0 - np.cumsum(dist.pmf)
    else:
        x = np.sort(dist.samples)
        s = 1.0 - np.arange(1, x.size + 1) / x.size
    ok = s > 1e-7
    ax.semilogy(
        x[ok], s[ok], color="#4c72b0", lw=1.8, label=f"annual loss ({dist.method})"
    )
    var = dist.quantile(q)
    el = model.frequency.mean * model.severity.mean
    sla = single_loss_approximation(model.severity, model.frequency, q)
    ax.axvline(el, color="g", ls="--", lw=1, label=f"EL {el:,.0f}")
    ax.axvline(var, color="r", lw=1.2, label=f"VaR {q:.1%} {var:,.0f}")
    ax.axvline(
        sla["sla"], color="orange", ls=":", lw=1.2, label=f"SLA {sla['sla']:,.0f}"
    )
    ax.axhline(1 - q, color="0.6", lw=0.8)
    ax.set_xlim(0, var * 1.6)
    ax.set_xlabel("annual loss")
    ax.set_ylabel("P(annual loss > x)")
    ax.set_title(f"Annual loss distribution: {model.name}")
    ax.legend(fontsize=8)
    return fig, ax


def method_comparison_plot(
    model: LDAModel,
    q: float = 0.999,
    table: pd.DataFrame | None = None,
    ax=None,
    seed=0,
):
    """VaR by each method, Monte Carlo with its confidence interval."""
    fig, ax = _ax(ax)
    t = table if table is not None else model.method_comparison(q, seed=seed)
    y = np.arange(len(t))
    ax.barh(
        y,
        t["var"],
        color=["#4c72b0", "#4c72b0", "#55a868", "#dd8452", "#dd8452"][: len(t)],
        alpha=0.85,
    )
    has = t["lo"].notna()
    ax.errorbar(
        t.loc[has, "var"],
        y[has.to_numpy()],
        xerr=[
            t.loc[has, "var"] - t.loc[has, "lo"],
            t.loc[has, "hi"] - t.loc[has, "var"],
        ],
        fmt="none",
        ecolor="k",
        capsize=4,
    )
    ax.set_yticks(y, t.index)
    for yi, (v, hi, d) in enumerate(zip(t["var"], t["hi"], t["vs_fft"])):
        if np.isfinite(v):
            ax.text(np.nanmax([v, hi]), yi, f"  {d:+.1%}", va="center", fontsize=8)
    ax.set_xlabel(f"VaR {q:.1%}")
    ax.set_title("Compound VaR by method (vs FFT)")
    return fig, ax


def cell_aggregation_plot(agg: CellAggregation, ax=None):
    """Standalone cell VaRs stacked against the diversified total and its contributions."""
    fig, ax = _ax(ax)
    names = list(agg.standalone.index)
    colors = plt.cm.tab10(np.arange(len(names)) % 10)
    for col, (vals, label) in enumerate(
        ((agg.standalone, "sum of standalone"), (agg.contributions, "diversified"))
    ):
        bottom = 0.0
        for i, n in enumerate(names):
            ax.bar(
                col,
                vals[n],
                bottom=bottom,
                color=colors[i],
                label=n if col == 0 else None,
            )
            bottom += vals[n]
        ax.text(col, bottom, f"{bottom:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1], ["sum of standalone", "diversified (copula)"])
    ax.set_ylabel(f"VaR {agg.q:.1%}")
    ax.set_title(
        f"Cell aggregation: diversification {agg.diversification_benefit:+.1%}"
    )
    ax.legend(fontsize=8)
    return fig, ax


def oprisk_dashboard(model: LDAModel, q: float = 0.999, seed=0, figsize=(13, 9)):
    """2x2: severity fit, frequency, annual loss curve, VaR by method."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    severity_fit_plot(model, ax=axes[0, 0])
    frequency_plot(model, ax=axes[0, 1])
    annual_loss_plot(model, q, ax=axes[1, 0])
    method_comparison_plot(model, q, ax=axes[1, 1], seed=seed)
    fig.tight_layout()
    return fig, axes
