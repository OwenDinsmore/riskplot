"""Insurance ruin theory: how much capital keeps a surplus process solvent.

The classical Cramer-Lundberg model describes an insurer's surplus as

    ``U(t) = u + c t - S(t)``,  ``S(t) = X_1 + ... + X_N(t)``,

with initial capital ``u``, claims arriving as a Poisson process of rate
``lam`` and i.i.d. claim sizes ``X`` with mean ``mu``.  Premiums are collected
continuously at ``c = (1 + theta) * lam * mu``, where ``theta > 0`` is the
safety loading.  *Ruin* is the first time the surplus drops below zero; it can
only happen at a claim.  Time is measured in the same units as ``1 / lam``
(``lam = 1`` means "one claim per unit of time on average").

The infinite-horizon ruin probability ``psi(u)`` does not depend on ``lam``.
This module computes it, and the finite-horizon ``psi(u, T)``, for any claim
size distribution, including heavy-tailed and empirical ones.

Severity distributions
    :func:`exponential`, :func:`gamma`, :func:`lognormal`, :func:`pareto`
    (Lomax, i.e. Pareto II starting at zero) and :func:`empirical` (a claims
    sample).  Each carries its survival function, limited expected value
    ``E[min(X, y)]`` (exact, so the equilibrium distribution needs no
    numerical integration), a sampler and, where it exists, the moment
    generating function.

Infinite-time ruin
    :func:`ruin_probability` - Pollaczek-Khinchine: ``psi(u) = P(L > u)``
    where the maximal aggregate loss ``L`` is a compound geometric sum
    (``P(N = n) = (1 - p) p^n``, ``p = 1 / (1 + theta)``) of ladder heights
    with the *equilibrium* density ``(1 - F(x)) / mu``.  The ladder heights
    are rounded up and down to a lattice and both compound distributions are
    computed exactly with the Panjer recursion, giving a **guaranteed
    bracket** ``psi_lower <= psi(u) <= psi_upper`` (the lattice error, not a
    statistical one) whose width shrinks with the grid step.
    :func:`adjustment_coefficient` - Lundberg's ``R`` solving
    ``M_X(R) = 1 + (1 + theta) mu R`` (``nan`` for heavy tails, which have no
    MGF).  :func:`ruin_table` adds the Lundberg bound ``exp(-R u)``, the
    Cramer-Lundberg approximation ``C exp(-R u)`` and, for heavy tails, the
    subexponential approximation ``psi(u) ~ (1 - F_e(u)) / theta``.

Finite time and simulation
    :func:`finite_time_ruin` - Monte Carlo ``psi(u, T)`` on a grid of capitals
    and horizons from one set of common random numbers (ruin by ``T`` happens
    iff ``max_i (S_i - c t_i) > u``), with Wilson intervals.
    :func:`simulate_ruin` - per-path ruin time and deficit at ruin for one
    capital.

Capital and pricing
    :func:`capital_for_target` - smallest capital with ``psi(u) <= target``
    (conservative: uses the upper bracket).
    :func:`loading_for_target` - smallest safety loading that achieves a target
    ruin probability at a given capital.
    :func:`ruin_surface` - ``psi`` over a capital x loading grid.
    :func:`bootstrap_ruin` - parameter risk: bootstrap a claims sample and
    recompute ``psi(u)``, ``R`` and required capital.  With a fixed money
    premium (``premium=``) the realised loading also varies with the
    resampled mean claim, which is usually the larger effect.

Plots
    :func:`ruin_curve_plot`, :func:`surplus_paths_plot`,
    :func:`finite_time_plot`, :func:`capital_plot`, :func:`ruin_dashboard`.

References: Asmussen and Albrecher (2010), *Ruin Probabilities*, ch. I, IV
and X; Panjer (1981) on the recursion; Dickson (2016), *Insurance Risk and
Ruin*, ch. 7-8 on discretised Pollaczek-Khinchine bounds; Embrechts and
Veraverbeke (1982) on the subexponential approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "Severity",
    "exponential",
    "gamma",
    "lognormal",
    "pareto",
    "empirical",
    "adjustment_coefficient",
    "ruin_probability",
    "ruin_table",
    "finite_time_ruin",
    "simulate_ruin",
    "capital_for_target",
    "loading_for_target",
    "ruin_surface",
    "bootstrap_ruin",
    "ruin_curve_plot",
    "surplus_paths_plot",
    "finite_time_plot",
    "capital_plot",
    "ruin_dashboard",
]


# --------------------------------------------------------------------------
# Severity distributions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Severity:
    """A positive claim-size distribution.

    Attributes
    ----------
    name : str
        Label used in plots and tables.
    mean : float
        ``E[X]``.
    sf : callable
        Survival function ``P(X > x)``.
    limited_mean : callable
        ``E[min(X, y)]``; the equilibrium CDF is ``limited_mean(y) / mean``.
    sample : callable
        ``sample(rng, size) -> ndarray`` of claim sizes.
    mgf, mgf_deriv : callable or None
        ``E[exp(r X)]`` and its derivative ``E[X exp(r X)]`` on
        ``0 <= r < r_max``; ``None`` for heavy-tailed distributions.
    r_max : float
        Upper end of the MGF domain (``inf`` for bounded samples).
    data : ndarray or None
        The claims sample for :func:`empirical`.
    """

    name: str
    mean: float
    sf: Callable[[np.ndarray], np.ndarray]
    limited_mean: Callable[[np.ndarray], np.ndarray]
    sample: Callable[[np.random.Generator, int], np.ndarray]
    mgf: Callable[[float], float] | None = None
    mgf_deriv: Callable[[float], float] | None = None
    r_max: float = 0.0
    data: np.ndarray | None = None

    @property
    def light_tailed(self) -> bool:
        """Whether an adjustment coefficient can exist (the MGF is finite)."""
        return self.mgf is not None

    def equilibrium_cdf(self, y) -> np.ndarray:
        """CDF of the ladder-height (equilibrium) distribution."""
        y = np.maximum(np.asarray(y, dtype=float), 0.0)
        return np.clip(self.limited_mean(y) / self.mean, 0.0, 1.0)


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def exponential(mean: float = 1.0) -> Severity:
    """Exponential claims; the one case with a closed-form ``psi(u)``."""
    m = _positive("mean", mean)
    return Severity(
        name=f"Exponential(mean={m:g})",
        mean=m,
        sf=lambda x: np.exp(-np.maximum(np.asarray(x, float), 0.0) / m),
        limited_mean=lambda y: m * (1.0 - np.exp(-np.asarray(y, float) / m)),
        sample=lambda rng, n: rng.exponential(m, size=n),
        mgf=lambda r: 1.0 / (1.0 - m * r),
        mgf_deriv=lambda r: m / (1.0 - m * r) ** 2,
        r_max=1.0 / m,
    )


def gamma(shape: float, scale: float = 1.0) -> Severity:
    """Gamma claims with ``E[X] = shape * scale``."""
    k = _positive("shape", shape)
    s = _positive("scale", scale)

    def limited(y):
        y = np.asarray(y, float)
        return k * s * stats.gamma.cdf(y, k + 1, scale=s) + y * stats.gamma.sf(
            y, k, scale=s
        )

    return Severity(
        name=f"Gamma(shape={k:g}, scale={s:g})",
        mean=k * s,
        sf=lambda x: stats.gamma.sf(x, k, scale=s),
        limited_mean=limited,
        sample=lambda rng, n: rng.gamma(k, s, size=n),
        mgf=lambda r: (1.0 - s * r) ** (-k),
        mgf_deriv=lambda r: k * s * (1.0 - s * r) ** (-k - 1),
        r_max=1.0 / s,
    )


def lognormal(mu: float, sigma: float) -> Severity:
    """Lognormal claims (``log X ~ N(mu, sigma^2)``); heavy-tailed, no ``R``."""
    mu = float(mu)
    sg = _positive("sigma", sigma)
    mean = float(np.exp(mu + 0.5 * sg**2))

    def limited(y):
        y = np.asarray(y, float)
        out = np.zeros_like(y)
        pos = y > 0
        ly = np.log(y[pos])
        out[pos] = mean * stats.norm.cdf((ly - mu - sg**2) / sg) + y[
            pos
        ] * stats.norm.sf((ly - mu) / sg)
        return out

    return Severity(
        name=f"Lognormal(mu={mu:g}, sigma={sg:g})",
        mean=mean,
        sf=lambda x: stats.lognorm.sf(x, sg, scale=np.exp(mu)),
        limited_mean=limited,
        sample=lambda rng, n: rng.lognormal(mu, sg, size=n),
    )


def pareto(alpha: float, scale: float = 1.0) -> Severity:
    """Lomax (Pareto II) claims, ``P(X > x) = (scale / (scale + x))^alpha``.

    Requires ``alpha > 1`` so that the mean ``scale / (alpha - 1)`` exists.
    """
    a = _positive("alpha", alpha)
    if a <= 1:
        raise ValueError("pareto needs alpha > 1 (finite mean)")
    s = _positive("scale", scale)

    def sf(x):
        x = np.maximum(np.asarray(x, float), 0.0)
        return (s / (s + x)) ** a

    return Severity(
        name=f"Pareto(alpha={a:g}, scale={s:g})",
        mean=s / (a - 1),
        sf=sf,
        limited_mean=lambda y: s
        / (a - 1)
        * (1.0 - (s / (s + np.maximum(np.asarray(y, float), 0.0))) ** (a - 1)),
        sample=lambda rng, n: s * ((1.0 - rng.random(n)) ** (-1.0 / a) - 1.0),
    )


def empirical(claims, name: str = "Empirical") -> Severity:
    """Claim sizes drawn from an observed sample (resampled with replacement).

    The empirical distribution has bounded support, so its MGF is finite for
    every ``r`` and an adjustment coefficient always exists - even when the
    data came from a heavy-tailed law.  Treat ``R`` and the Cramer-Lundberg
    approximation of a heavy-tailed sample with caution; the
    Pollaczek-Khinchine bracket itself is exact for the empirical law.
    """
    x = np.asarray(claims, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size < 2:
        raise ValueError("empirical needs at least two finite claims")
    if np.any(x < 0):
        raise ValueError("claim sizes must be non-negative")
    if not np.any(x > 0):
        raise ValueError("at least one claim must be positive")
    xs = np.sort(x)
    n = xs.size
    cs = np.concatenate([[0.0], np.cumsum(xs)])
    mean = float(cs[-1] / n)
    xmax = float(xs[-1])

    def sf(y):
        y = np.asarray(y, float)
        return (n - np.searchsorted(xs, y, side="right")) / n

    def limited(y):
        y = np.asarray(y, float)
        k = np.searchsorted(xs, y, side="right")
        return (cs[k] + y * (n - k)) / n

    def mgf(r):
        return float(np.mean(np.exp(r * xs)))

    def mgf_deriv(r):
        return float(np.mean(xs * np.exp(r * xs)))

    return Severity(
        name=f"{name} (n={n})",
        mean=mean,
        sf=sf,
        limited_mean=limited,
        sample=lambda rng, size: rng.choice(xs, size=size, replace=True),
        mgf=mgf,
        mgf_deriv=mgf_deriv,
        r_max=700.0 / xmax,  # exp overflow guard; the root is far below this
        data=xs,
    )


# --------------------------------------------------------------------------
# Infinite-time ruin
# --------------------------------------------------------------------------


def _check_theta(theta: float) -> float:
    theta = float(theta)
    if not np.isfinite(theta) or theta <= 0:
        raise ValueError(
            "the safety loading theta must be > 0 (otherwise ruin is certain)"
        )
    return theta


def adjustment_coefficient(theta: float, severity: Severity) -> float:
    """Lundberg's adjustment coefficient ``R``.

    The positive root of ``M_X(r) = 1 + (1 + theta) * mu * r``.  Returns
    ``nan`` when the claim distribution has no MGF (heavy tails).
    """
    theta = _check_theta(theta)
    if not severity.light_tailed:
        return float("nan")
    mu = severity.mean

    def h(r):
        return severity.mgf(r) - 1.0 - (1.0 + theta) * mu * r

    r_max = severity.r_max
    hi = min(1.0 / mu, 0.5 * r_max)
    for _ in range(200):
        val = h(hi)
        if np.isfinite(val) and val > 0:
            break
        nxt = 2.0 * hi
        hi = nxt if nxt < r_max else 0.5 * (hi + r_max)
    else:  # pragma: no cover - defensive
        raise RuntimeError("could not bracket the adjustment coefficient")
    lo = hi
    while h(lo) >= 0 and lo > 1e-300:
        lo *= 0.5
    return float(optimize.brentq(h, lo, hi, xtol=1e-14, rtol=1e-12))


def _cramer_lundberg_constant(theta: float, severity: Severity, R: float) -> float:
    if not np.isfinite(R):
        return float("nan")
    mu = severity.mean
    return float(theta * mu / (severity.mgf_deriv(R) - (1.0 + theta) * mu))


def _panjer_geometric(f: np.ndarray, p: float) -> np.ndarray:
    """Compound geometric pmf on a lattice, ``P(N = n) = (1 - p) p^n``."""
    n = f.size
    g = np.empty(n)
    denom = 1.0 - p * f[0]
    g[0] = (1.0 - p) / denom
    coef = p / denom
    for k in range(1, n):
        g[k] = coef * np.dot(f[1 : k + 1], g[k - 1 :: -1])
    return g


def _pk_bracket(severity: Severity, theta: float, u_max: float, n: int):
    """Lattice step and lower/upper CDFs of the maximal aggregate loss."""
    h = u_max / n
    grid = np.arange(n + 2) * h
    Fe = severity.equilibrium_cdf(grid)
    p = 1.0 / (1.0 + theta)
    # rounded up: mass of (k-1, k]h at kh  -> stochastically larger -> upper psi
    f_up = np.zeros(n + 1)
    f_up[1:] = np.diff(Fe[: n + 1])
    # rounded down: mass of [k, k+1)h at kh -> lower psi
    f_dn = np.diff(Fe[: n + 2])
    G_up = np.cumsum(_panjer_geometric(f_up, p))
    G_dn = np.cumsum(_panjer_geometric(f_dn, p))
    return h, G_dn, G_up


def ruin_probability(
    u,
    theta: float,
    severity: Severity,
    n: int = 2000,
    u_max: float | None = None,
) -> pd.DataFrame:
    """Infinite-horizon ruin probability ``psi(u)`` with a guaranteed bracket.

    Parameters
    ----------
    u : float or array-like
        Initial capital(s), ``>= 0``.
    theta : float
        Safety loading, ``> 0``.
    severity : Severity
        Claim size distribution.
    n : int
        Lattice points between 0 and ``u_max``; the bracket width is about
        ``|psi'(u)| * u_max / n``.
    u_max : float, optional
        Top of the lattice (defaults to ``max(u)``).

    Returns
    -------
    DataFrame with ``u``, ``psi`` (bracket midpoint), ``psi_lower``,
    ``psi_upper``.  ``psi(0) = 1 / (1 + theta)`` exactly for every claim law.
    """
    theta = _check_theta(theta)
    u = np.atleast_1d(np.asarray(u, dtype=float))
    if np.any(~np.isfinite(u)) or np.any(u < 0):
        raise ValueError("capital u must be finite and >= 0")
    if int(n) < 10:
        raise ValueError("n must be at least 10")
    n = int(n)
    top = float(np.max(u)) if u_max is None else float(u_max)
    if top < float(np.max(u)):
        raise ValueError("u_max must be >= max(u)")
    p0 = 1.0 / (1.0 + theta)
    if top <= 0:
        lo = up = np.full(u.size, p0)
    else:
        h, G_dn, G_up = _pk_bracket(severity, theta, top, n)
        k = np.minimum(np.floor(u / h + 1e-9).astype(int), n)
        lo = np.clip(1.0 - G_dn[k], 0.0, 1.0)
        up = np.clip(1.0 - G_up[k], 0.0, 1.0)
        # P(L > 0) = p exactly for continuous ladder heights; the down-rounded
        # lattice puts mass at 0 and would understate it.
        zero = u == 0
        lo[zero] = up[zero] = p0
        lo = np.minimum(lo, up)
    return pd.DataFrame(
        {"u": u, "psi": 0.5 * (lo + up), "psi_lower": lo, "psi_upper": up}
    )


def ruin_table(u, theta: float, severity: Severity, n: int = 2000) -> pd.DataFrame:
    """Ruin probability next to its classical bounds and approximations.

    Columns: ``psi``, ``psi_lower``, ``psi_upper`` (Pollaczek-Khinchine
    bracket), ``lundberg_bound`` ``exp(-R u)``, ``cramer_lundberg``
    ``C exp(-R u)`` and ``heavy_tail`` ``(1 - F_e(u)) / theta`` (the
    subexponential asymptote, reported for every law; it is the right one
    only for heavy tails).  ``attrs`` hold ``R`` and ``C``.
    """
    theta = _check_theta(theta)
    out = ruin_probability(u, theta, severity, n=n)
    R = adjustment_coefficient(theta, severity)
    C = _cramer_lundberg_constant(theta, severity, R)
    uu = out["u"].to_numpy()
    out["lundberg_bound"] = np.exp(-R * uu) if np.isfinite(R) else np.nan
    out["cramer_lundberg"] = C * np.exp(-R * uu) if np.isfinite(R) else np.nan
    out["heavy_tail"] = (1.0 - severity.equilibrium_cdf(uu)) / theta
    out.attrs.update({"R": R, "C": C, "theta": theta, "severity": severity.name})
    return out


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


def _wilson(k: np.ndarray, n: int, z: float = 1.959963984540054):
    k = np.asarray(k, float)
    phat = k / n
    den = 1.0 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / den
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / den
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def _simulate_claims(severity, theta, T, lam, n_paths, rng):
    counts = rng.poisson(lam * T, size=n_paths)
    total = int(counts.sum())
    path = np.repeat(np.arange(n_paths), counts)
    times = rng.uniform(0.0, T, size=total)
    order = np.lexsort((times, path))
    times = times[order]
    sizes = severity.sample(rng, total)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    cum = np.cumsum(sizes)
    if total:
        offset = np.repeat(np.where(starts > 0, cum[starts - 1], 0.0), counts)
    else:
        offset = np.zeros(0)
    S = cum - offset
    c = (1.0 + theta) * lam * severity.mean
    return counts, starts, path, times, sizes, S - c * times, c


def _check_sim(T, lam, n_paths):
    _positive("T", T)
    _positive("lam", lam)
    if int(n_paths) < 1:
        raise ValueError("n_paths must be >= 1")


def finite_time_ruin(
    u,
    theta: float,
    severity: Severity,
    T,
    lam: float = 1.0,
    n_paths: int = 5000,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Monte Carlo ruin probability by horizon ``T``.

    All capitals and horizons share one set of simulated claims, so the
    surface is monotone (more capital -> less ruin, longer horizon -> more).

    Returns
    -------
    DataFrame with ``u``, ``T``, ``psi``, ``ci_lower``, ``ci_upper``
    (95% Wilson) and ``n_paths``.
    """
    theta = _check_theta(theta)
    u = np.atleast_1d(np.asarray(u, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))
    if np.any(u < 0):
        raise ValueError("capital u must be >= 0")
    _check_sim(T.max(), lam, n_paths)
    if np.any(T <= 0):
        raise ValueError("horizons T must be > 0")
    rng = np.random.default_rng(seed)
    counts, starts, _, times, _, v, _ = _simulate_claims(
        severity, theta, float(T.max()), lam, int(n_paths), rng
    )
    has = counts > 0
    rows = []
    for t in np.sort(T):
        vv = np.where(times <= t, v, -np.inf)
        D = np.zeros(int(n_paths))
        if vv.size:
            D[has] = np.maximum.reduceat(vv, starts[has])
        D = np.maximum(D, 0.0)
        k = (D[None, :] > u[:, None]).sum(axis=1)
        lo, hi = _wilson(k, int(n_paths))
        for ui, ki, li, hi_ in zip(u, k, lo, hi):
            rows.append((ui, t, ki / n_paths, li, hi_))
    out = pd.DataFrame(rows, columns=["u", "T", "psi", "ci_lower", "ci_upper"])
    out["n_paths"] = int(n_paths)
    return out


def simulate_ruin(
    u: float,
    theta: float,
    severity: Severity,
    T: float,
    lam: float = 1.0,
    n_paths: int = 5000,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Per-path ruin outcome for one capital.

    Returns one row per path: ``ruined``, ``ruin_time`` (``nan`` if not
    ruined), ``deficit`` (``-U`` just after ruin) and ``n_claims``.
    """
    theta = _check_theta(theta)
    u = float(u)
    if u < 0:
        raise ValueError("capital u must be >= 0")
    _check_sim(T, lam, n_paths)
    rng = np.random.default_rng(seed)
    counts, _, path, times, _, v, _ = _simulate_claims(
        severity, theta, float(T), lam, int(n_paths), rng
    )
    hit = np.flatnonzero(v > u)
    first_paths, first_idx = np.unique(path[hit], return_index=True)
    idx = hit[first_idx]
    ruin_time = np.full(int(n_paths), np.nan)
    deficit = np.full(int(n_paths), np.nan)
    ruin_time[first_paths] = times[idx]
    deficit[first_paths] = v[idx] - u
    return pd.DataFrame(
        {
            "ruined": ~np.isnan(ruin_time),
            "ruin_time": ruin_time,
            "deficit": deficit,
            "n_claims": counts,
        }
    )


# --------------------------------------------------------------------------
# Capital and pricing
# --------------------------------------------------------------------------


def _check_target(target: float) -> float:
    target = float(target)
    if not 0 < target < 1:
        raise ValueError("target ruin probability must be in (0, 1)")
    return target


def capital_for_target(
    target: float, theta: float, severity: Severity, n: int = 4000
) -> dict:
    """Smallest initial capital with ``psi(u) <= target``.

    Returns a dict with ``capital`` (from the upper bracket, so
    ``psi(capital) <= target`` is guaranteed up to float error),
    ``capital_lower`` (from the lower bracket; the true answer lies between),
    ``step`` (lattice step) and ``cramer_lundberg`` (``log(C/target) / R``,
    ``nan`` for heavy tails).
    """
    target = _check_target(target)
    theta = _check_theta(theta)
    R = adjustment_coefficient(theta, severity)
    C = _cramer_lundberg_constant(theta, severity, R)
    cl = float(max(np.log(C / target) / R, 0.0)) if np.isfinite(R) else np.nan
    if target >= 1.0 / (1.0 + theta):
        return {
            "capital": 0.0,
            "capital_lower": 0.0,
            "step": 0.0,
            "cramer_lundberg": cl,
        }
    top = cl * 2.0 if np.isfinite(cl) and cl > 0 else 10.0 * severity.mean
    for _ in range(60):
        h, G_dn, G_up = _pk_bracket(severity, theta, top, n)
        psi_up = 1.0 - G_up
        if psi_up[-1] <= target:
            break
        top *= 2.0
    else:
        raise RuntimeError("ruin probability never fell to the target")
    psi_dn = 1.0 - G_dn
    k_up = int(np.argmax(psi_up <= target))
    k_dn = int(np.argmax(psi_dn <= target))
    return {
        "capital": k_up * h,
        "capital_lower": k_dn * h,
        "step": h,
        "cramer_lundberg": cl,
    }


def loading_for_target(
    target: float,
    u: float,
    severity: Severity,
    n: int = 2000,
    tol: float = 1e-6,
) -> float:
    """Smallest safety loading ``theta`` with ``psi(u; theta) <= target``.

    Uses the upper bracket, so the returned loading is conservative.
    """
    target = _check_target(target)
    u = float(u)
    if u < 0:
        raise ValueError("capital u must be >= 0")

    def psi(theta):
        return float(ruin_probability(u, theta, severity, n=n)["psi_upper"].iloc[0])

    lo, hi = 0.0, 0.5
    while psi(hi) > target:
        lo, hi = hi, hi * 2.0
        if hi > 1e8:
            raise RuntimeError("no finite loading reaches the target")
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if psi(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def ruin_surface(u_grid, theta_grid, severity: Severity, n: int = 1000) -> pd.DataFrame:
    """``psi(u)`` (bracket midpoint) on a capital x loading grid.

    Returns a DataFrame indexed by ``theta`` with one column per ``u``.
    """
    u_grid = np.asarray(u_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    rows = [
        ruin_probability(u_grid, th, severity, n=n)["psi"].to_numpy()
        for th in theta_grid
    ]
    out = pd.DataFrame(rows, index=pd.Index(theta_grid, name="theta"), columns=u_grid)
    out.columns.name = "u"
    return out


def bootstrap_ruin(
    claims,
    u: float,
    theta: float | None = None,
    premium: float | None = None,
    lam: float = 1.0,
    target: float | None = None,
    n_boot: int = 200,
    n: int = 800,
    level: float = 0.9,
    seed: int | None = 0,
) -> dict:
    """Parameter risk in ``psi(u)`` from a finite claims sample.

    Give exactly one of ``theta`` (loading held fixed, i.e. premiums reprice
    with the mean claim) or ``premium`` (premium income per unit time held
    fixed, so each resample has loading ``premium / (lam * mean) - 1``;
    resamples with no positive loading count as certain ruin).

    Returns a dict with point estimates (``psi``, ``R``, ``theta``, and
    ``capital`` if ``target`` is given), percentile intervals at ``level``
    (``psi_ci``, ``R_ci``, ``capital_ci``) and the per-resample ``draws``.
    """
    if (theta is None) == (premium is None):
        raise ValueError("give exactly one of theta or premium")
    x = np.asarray(claims, dtype=float).ravel()
    sev0 = empirical(x)
    lam = _positive("lam", lam)
    if premium is not None:
        premium = _positive("premium", premium)
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")

    def one(sev):
        th = theta if premium is None else premium / (lam * sev.mean) - 1.0
        if th <= 0:
            return th, 1.0, 0.0, np.inf
        ps = float(ruin_probability(u, th, sev, n=n)["psi"].iloc[0])
        R = adjustment_coefficient(th, sev)
        cap = (
            capital_for_target(target, th, sev, n=n)["capital"]
            if target is not None
            else np.nan
        )
        return th, ps, R, cap

    th0, ps0, R0, cap0 = one(sev0)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(int(n_boot)):
        xb = rng.choice(sev0.data, size=sev0.data.size, replace=True)
        if not np.any(xb > 0):
            continue
        draws.append(one(empirical(xb)))
    d = pd.DataFrame(draws, columns=["theta", "psi", "R", "capital"])
    q = [(1 - level) / 2, (1 + level) / 2]
    out = {
        "psi": ps0,
        "R": R0,
        "theta": th0,
        "psi_ci": tuple(d["psi"].quantile(q)),
        "R_ci": tuple(d["R"].quantile(q)),
        "theta_ci": tuple(d["theta"].quantile(q)),
        "share_no_loading": float((d["theta"] <= 0).mean()),
        "draws": d,
    }
    if target is not None:
        out["capital"] = cap0
        out["capital_ci"] = tuple(d["capital"].quantile(q))
    return out


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def _ax(ax, figsize=(7, 4.5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def ruin_curve_plot(
    theta: float,
    severity: Severity,
    u_max: float | None = None,
    mc: pd.DataFrame | None = None,
    n: int = 2000,
    ax=None,
):
    """``psi(u)`` bracket on a log scale with Lundberg / Cramer-Lundberg /
    heavy-tail approximations, and optional Monte Carlo points (the output of
    :func:`finite_time_ruin`; the longest horizon is shown)."""
    fig, ax = _ax(ax)
    if u_max is None:
        R = adjustment_coefficient(theta, severity)
        u_max = 6.0 / R if np.isfinite(R) else 40.0 * severity.mean
    u = np.linspace(0.0, u_max, 200)
    tab = ruin_table(u, theta, severity, n=n)
    ax.fill_between(u, tab["psi_lower"], tab["psi_upper"], color="C0", alpha=0.3)
    ax.plot(u, tab["psi"], color="C0", lw=2, label=r"$\psi(u)$ (Pollaczek-Khinchine)")
    if np.isfinite(tab.attrs["R"]):
        ax.plot(
            u,
            tab["lundberg_bound"],
            "--",
            color="C3",
            label=r"Lundberg bound $e^{-Ru}$",
        )
        ax.plot(
            u,
            tab["cramer_lundberg"],
            ":",
            color="C2",
            lw=2,
            label=r"Cramér-Lundberg $Ce^{-Ru}$",
        )
    else:
        ax.plot(
            u,
            tab["heavy_tail"],
            ":",
            color="C1",
            lw=2,
            label=r"heavy-tail $\bar F_e(u)/\theta$",
        )
    if mc is not None and len(mc):
        m = mc[mc["T"] == mc["T"].max()]
        err = np.vstack([m["psi"] - m["ci_lower"], m["ci_upper"] - m["psi"]])
        ax.errorbar(
            m["u"],
            m["psi"],
            yerr=err,
            fmt="o",
            color="k",
            ms=4,
            label=f"Monte Carlo, T={m['T'].iloc[0]:g}",
        )
    ax.set_yscale("log")
    floor = max(float(tab["psi_lower"].clip(lower=1e-12).min()), 1e-8)
    ax.set_ylim(floor / 2, 1.0)
    ax.set_xlabel("initial capital u")
    ax.set_ylabel("ruin probability")
    ax.set_title(f"Ruin probability - {severity.name}, θ={theta:g}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    return fig


def surplus_paths_plot(
    u: float,
    theta: float,
    severity: Severity,
    T: float,
    lam: float = 1.0,
    n_paths: int = 20,
    seed: int | None = 0,
    ax=None,
):
    """Sample surplus paths; ruined paths in red, stopped at ruin."""
    theta = _check_theta(theta)
    _check_sim(T, lam, n_paths)
    fig, ax = _ax(ax)
    rng = np.random.default_rng(seed)
    counts, starts, _, times, sizes, _, c = _simulate_claims(
        severity, theta, float(T), lam, int(n_paths), rng
    )
    n_ruined = 0
    for j in range(int(n_paths)):
        t = times[starts[j] : starts[j] + counts[j]]
        x = sizes[starts[j] : starts[j] + counts[j]]
        S_before = np.concatenate([[0.0], np.cumsum(x)[:-1]])
        before = u + c * t - S_before
        after = before - x
        xs = np.concatenate([[0.0], np.repeat(t, 2), [T]])
        ys = np.concatenate(
            [
                [u],
                np.column_stack([before, after]).ravel(),
                [after[-1] + c * (T - t[-1]) if t.size else u + c * T],
            ]
        )
        ruined = np.flatnonzero(after < 0)
        if ruined.size:
            n_ruined += 1
            stop = 2 * ruined[0] + 3
            ax.plot(xs[:stop], ys[:stop], color="C3", lw=1)
            ax.plot(xs[stop - 1], ys[stop - 1], "x", color="C3")
        else:
            ax.plot(xs, ys, color="C0", lw=0.8, alpha=0.6)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("time")
    ax.set_ylabel("surplus U(t)")
    ax.set_title(f"Surplus paths: u={u:g}, θ={theta:g} ({n_ruined}/{n_paths} ruined)")
    ax.grid(alpha=0.3)
    return fig


def finite_time_plot(
    mc: pd.DataFrame,
    theta: float | None = None,
    severity: Severity | None = None,
    ax=None,
):
    """``psi(u, T)`` against horizon for each capital, with Wilson bands and
    (if ``theta`` and ``severity`` are given) the infinite-time level."""
    fig, ax = _ax(ax)
    for i, (u, g) in enumerate(mc.groupby("u")):
        g = g.sort_values("T")
        ax.plot(g["T"], g["psi"], color=f"C{i}", marker="o", ms=3, label=f"u={u:g}")
        ax.fill_between(g["T"], g["ci_lower"], g["ci_upper"], color=f"C{i}", alpha=0.2)
        if theta is not None and severity is not None:
            inf = float(ruin_probability(u, theta, severity)["psi"].iloc[0])
            ax.axhline(inf, color=f"C{i}", ls="--", lw=1)
    ax.set_xlabel("horizon T")
    ax.set_ylabel("P(ruin by T)")
    ax.set_title("Finite-horizon ruin (dashed: infinite horizon)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def capital_plot(
    severity: Severity,
    thetas: Sequence[float] = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5),
    targets: Sequence[float] = (0.05, 0.01, 0.001),
    n: int = 2000,
    ax=None,
):
    """Required capital (in units of the mean claim) against safety loading
    for several target ruin probabilities."""
    fig, ax = _ax(ax)
    thetas = np.asarray(thetas, dtype=float)
    for i, tgt in enumerate(targets):
        caps = [
            capital_for_target(tgt, th, severity, n=n)["capital"] / severity.mean
            for th in thetas
        ]
        ax.plot(thetas, caps, marker="o", color=f"C{i}", label=f"ψ ≤ {tgt:g}")
    ax.set_xlabel("safety loading θ")
    ax.set_ylabel("capital / mean claim")
    ax.set_title(f"Capital for a target ruin probability - {severity.name}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def ruin_dashboard(
    theta: float,
    severity: Severity,
    u: float | None = None,
    T: float = 100.0,
    lam: float = 1.0,
    n_paths: int = 2000,
    seed: int | None = 0,
):
    """2 x 2 dashboard: ruin curve with MC check, surplus paths, finite-time
    ruin and capital vs loading."""
    theta = _check_theta(theta)
    if u is None:
        u = 5.0 * severity.mean
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    us = np.array([0.0, 0.5, 1.0, 2.0]) * u
    Ts = np.linspace(T / 10, T, 10)
    mc = finite_time_ruin(us, theta, severity, Ts, lam=lam, n_paths=n_paths, seed=seed)
    ruin_curve_plot(theta, severity, u_max=3 * u, mc=mc, ax=axes[0, 0])
    surplus_paths_plot(u, theta, severity, T, lam=lam, seed=seed, ax=axes[0, 1])
    finite_time_plot(mc, theta, severity, ax=axes[1, 0])
    capital_plot(severity, ax=axes[1, 1])
    fig.tight_layout()
    return fig
