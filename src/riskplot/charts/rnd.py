"""Option-implied risk-neutral densities and the tail risk they price.

A strip of European option prices on one expiry pins down the market's
risk-neutral distribution of the underlying at that expiry: by Breeden and
Litzenberger (1978) the density is the discounted second strike derivative of
the call price, ``q(K) = e^{rT} d^2 C / dK^2``.  That distribution answers
questions a historical VaR cannot: what the options market charges for a 20%
crash by December, how fat the left tail is relative to a lognormal, and
whether the skew steepened this week.

Conventions: ``T`` is in years, ``r`` and ``q`` are continuously compounded
rates, prices are per unit of underlying, ``F = S e^{(r - q) T}`` is the
forward and ``D = e^{-rT}`` the discount factor.  Densities are of the price
``S_T`` under the ``T``-forward measure.

Quotes
    :func:`black_price`, :func:`implied_vol` - Black (forward) pricing and a
    vectorised implied-volatility solver.
    :func:`otm_calls` - merge calls and puts into one call curve using the
    out-of-the-money side of each strike (put-call parity for the rest).
    :func:`quote_screen` - static no-arbitrage checks on a call curve
    (bounds, monotone, slope, butterfly convexity) with a reason per strike.

Densities
    :func:`breeden_litzenberger` - raw finite-difference density on the
    quoted (possibly uneven) strikes; negative values flag butterfly
    arbitrage or noise.
    :func:`smoothed_density` - fit a smoothing spline to implied vol in
    log-moneyness, extend it with slope-matched, flattening wings, reprice a
    fine call grid and differentiate (Shimko / Malz style).  Reports the raw
    mass, clipped negative mass, the mass inside the quoted strike range and
    the martingale error ``E[S_T] - F``.
    :func:`lognormal_mixture` - two-lognormal mixture fit (Bahra 1997,
    Melick-Thomas 1997) with the forward constraint imposed exactly.
    :func:`lognormal_density` - the Black benchmark at one volatility.

Statistics
    :func:`density_moments` - mean, volatility, skew and excess kurtosis of
    ``S_T`` and of the log return from any density grid.
    :func:`bkm_moments` - Bakshi-Kapadia-Madan (2003) model-free variance,
    skew and kurtosis of the log return from out-of-the-money option prices.
    :func:`tail_probabilities` - risk-neutral probability of finishing below
    (or above) price or return thresholds, next to the lognormal at the
    at-the-money vol.
    :func:`density_quantiles` - risk-neutral quantiles (the option-implied
    "VaR" of the terminal price).
    :func:`pit_evaluation` - probability-integral-transform backtest of a
    sequence of densities against realised prices: KS, Berkowitz (2001)
    likelihood ratio, and the left-tail coverage of a chosen quantile.

Plots
    :func:`smile_plot`, :func:`density_plot`, :func:`tail_plot`,
    :func:`pit_plot`, :func:`rnd_dashboard`.

Risk-neutral probabilities include risk premia, so they overstate real-world
crash odds; :func:`pit_evaluation` measures how far.  References: Breeden and
Litzenberger (1978); Shimko (1993); Malz (1997); Bahra (1997); Bakshi,
Kapadia and Madan (2003); Berkowitz (2001); Figlewski (2010) on tails.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import interpolate, optimize, stats

__all__ = [
    "black_price",
    "implied_vol",
    "otm_calls",
    "quote_screen",
    "breeden_litzenberger",
    "smoothed_density",
    "lognormal_mixture",
    "lognormal_density",
    "density_moments",
    "bkm_moments",
    "tail_probabilities",
    "density_quantiles",
    "pit_evaluation",
    "smile_plot",
    "density_plot",
    "tail_plot",
    "pit_plot",
    "rnd_dashboard",
]


# --------------------------------------------------------------------------
# pricing helpers
# --------------------------------------------------------------------------


def _check_T(T):
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be a positive number of years")
    return T


def _fwd_disc(spot, T, r, q):
    T = _check_T(T)
    spot = float(spot)
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("spot must be positive")
    return spot * np.exp((r - q) * T), float(np.exp(-r * T))


def black_price(forward, strike, T, vol, discount=1.0, call=True):
    """Black (1976) price of a European option on the forward.

    ``discount * [F N(d1) - K N(d2)]`` for calls, the parity put otherwise.
    Vectorised over ``strike`` and ``vol``; ``vol = 0`` returns the discounted
    intrinsic value.
    """
    F = np.asarray(forward, dtype=float)
    K = np.asarray(strike, dtype=float)
    s = np.asarray(vol, dtype=float) * np.sqrt(_check_T(T))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * s**2) / s
        d2 = d1 - s
        c = F * stats.norm.cdf(d1) - K * stats.norm.cdf(d2)
    c = np.where(s > 0, c, np.maximum(F - K, 0.0))
    c = discount * c
    if call:
        return c
    return c - discount * (F - K)


def implied_vol(prices, strikes, forward, T, discount=1.0, call=True, tol=1e-10):
    """Black implied volatility for each price (NaN when outside no-arb bounds).

    ``call`` may be a bool or an array of bools (one per quote).
    """
    prices = np.atleast_1d(np.asarray(prices, dtype=float))
    strikes = np.broadcast_to(np.asarray(strikes, dtype=float), prices.shape)
    calls = np.broadcast_to(np.asarray(call, dtype=bool), prices.shape)
    T = _check_T(T)
    out = np.full(prices.shape, np.nan)
    for i, (p, k, c) in enumerate(zip(prices, strikes, calls)):
        if not (np.isfinite(p) and np.isfinite(k) and k > 0):
            continue
        # convert puts to calls so one bracket works
        pc = p if c else p + discount * (forward - k)
        lo = discount * max(forward - k, 0.0)
        hi = discount * forward
        if pc <= lo + tol * hi or pc >= hi * (1 - 1e-12):
            continue

        def f(v, pc=pc, k=k):
            return float(black_price(forward, k, T, v, discount)) - pc

        try:
            out[i] = optimize.brentq(f, 1e-6, 10.0, xtol=tol, maxiter=200)
        except ValueError:
            continue
    return out


def otm_calls(strikes, forward, discount=1.0, calls=None, puts=None) -> pd.DataFrame:
    """One call-price curve from calls and/or puts on the same expiry.

    At each strike the out-of-the-money quote is used (puts below the forward,
    calls at or above it), converting puts to calls by put-call parity
    ``C = P + D (F - K)``.  If only one side is quoted at a strike that side is
    used.  Returns columns ``strike``, ``call`` and ``source``.
    """
    K = np.asarray(strikes, dtype=float)
    n = len(K)
    C = np.full(n, np.nan) if calls is None else np.asarray(calls, dtype=float)
    P = np.full(n, np.nan) if puts is None else np.asarray(puts, dtype=float)
    if C.shape != K.shape or P.shape != K.shape:
        raise ValueError("calls/puts must have one price per strike")
    from_put = P + discount * (forward - K)
    use_put = (K < forward) & np.isfinite(P)
    use_put |= ~np.isfinite(C) & np.isfinite(P)
    call = np.where(use_put, from_put, C)
    src = np.where(use_put, "put", np.where(np.isfinite(C), "call", "missing"))
    df = pd.DataFrame({"strike": K, "call": call, "source": src})
    return df.sort_values("strike").reset_index(drop=True)


def quote_screen(strikes, calls, forward, discount=1.0, tol=1e-8) -> pd.DataFrame:
    """Static no-arbitrage screen of a call curve on one expiry.

    Flags per strike: ``bounds`` (outside ``[D (F-K)+, D F]``), ``monotone``
    (call price rises with strike), ``slope`` (falls faster than ``D`` per
    unit strike) and ``convexity`` (negative butterfly around the strike).
    ``ok`` is True when no flag fires; ``reason`` lists the flags.
    """
    K = np.asarray(strikes, dtype=float)
    C = np.asarray(calls, dtype=float)
    order = np.argsort(K)
    K, C = K[order], C[order]
    n = len(K)
    scale = tol * discount * forward
    bounds = (C < discount * np.maximum(forward - K, 0) - scale) | (
        C > discount * forward + scale
    )
    monotone = np.zeros(n, bool)
    slope = np.zeros(n, bool)
    convex = np.zeros(n, bool)
    if n >= 2:
        dk = np.diff(K)
        s = np.diff(C) / dk
        up = s > scale
        steep = s < -discount - scale
        monotone[1:] |= up
        monotone[:-1] |= up
        slope[1:] |= steep
        slope[:-1] |= steep
        if n >= 3:
            bad = np.diff(s) < -scale / np.maximum(dk[1:], 1e-12)
            convex[1:-1] = bad
    df = pd.DataFrame(
        {
            "strike": K,
            "call": C,
            "bounds": bounds,
            "monotone": monotone,
            "slope": slope,
            "convexity": convex,
        }
    )
    flags = ["bounds", "monotone", "slope", "convexity"]
    df["ok"] = ~df[flags].any(axis=1)
    df["reason"] = [
        ",".join(f for f in flags if row[f]) for _, row in df[flags].iterrows()
    ]
    return df


# --------------------------------------------------------------------------
# densities
# --------------------------------------------------------------------------


def breeden_litzenberger(strikes, calls, discount=1.0) -> pd.DataFrame:
    """Raw Breeden-Litzenberger density on quoted strikes.

    Second divided difference on an uneven grid, divided by ``discount``.
    Also returns the risk-neutral survival ``P(S_T > K) = -dC/dK / D`` at the
    midpoints between strikes.  Negative ``density`` values mean butterfly
    arbitrage or quote noise - the reason to smooth first.
    """
    K = np.asarray(strikes, dtype=float)
    C = np.asarray(calls, dtype=float)
    ok = np.isfinite(K) & np.isfinite(C)
    K, C = K[ok], C[ok]
    order = np.argsort(K)
    K, C = K[order], C[order]
    if len(K) < 3:
        raise ValueError("need at least three strikes")
    h1 = K[1:-1] - K[:-2]
    h2 = K[2:] - K[1:-1]
    s1 = (C[1:-1] - C[:-2]) / h1
    s2 = (C[2:] - C[1:-1]) / h2
    dens = 2 * (s2 - s1) / (h1 + h2) / discount
    surv = -np.diff(C) / np.diff(K) / discount
    mid = 0.5 * (K[1:] + K[:-1])
    out = pd.DataFrame({"strike": K[1:-1], "density": dens})
    out["survival_left"] = surv[:-1]
    out["survival_right"] = surv[1:]
    out.attrs["survival"] = pd.Series(surv, index=mid, name="P(S_T>K)")
    out.attrs["negative_points"] = int((dens < 0).sum())
    return out


class _Smile:
    """Smoothing spline of implied vol in log-moneyness ``k = ln(K / F)``.

    Only used inside the quoted range; beyond it the vol is held at the edge
    value (the density there comes from the tails, not from the smile).
    """

    def __init__(self, k, iv, w=None, smoothing=None):
        order = np.argsort(k)
        k, iv = k[order], iv[order]
        w = None if w is None else np.asarray(w, float)[order]
        n = len(k)
        if smoothing is None:
            smoothing = n * (1e-3) ** 2  # ~0.1 vol point rms residual
        self.spline = interpolate.UnivariateSpline(
            k, iv, w=w, k=min(3, n - 1), s=smoothing
        )
        self.kmin, self.kmax = float(k[0]), float(k[-1])
        self.floor = max(0.25 * float(np.min(iv)), 1e-4)

    def __call__(self, k):
        k = np.clip(np.asarray(k, dtype=float), self.kmin, self.kmax)
        return np.maximum(self.spline(k), self.floor)


def smoothed_density(
    strikes,
    calls,
    spot,
    T,
    r=0.0,
    q=0.0,
    smoothing=None,
    weights=None,
    n_grid=2001,
    tail_tol=1e-7,
    min_tail_index=1.5,
) -> dict:
    """Smooth risk-neutral density from a call curve.

    Inside the quoted strikes: implied vols are fitted with a cubic
    smoothing spline in log-moneyness ``ln(K / F)`` (``smoothing`` is
    scipy's ``s``; the default allows ~0.1 vol point rms residual), calls are
    repriced on ``n_grid`` uniform strikes and differentiated twice
    (Shimko 1993, Malz 1997).

    Beyond the quotes nothing is observed except how much probability lies
    there: ``P(S_T < K_min) = 1 + e^{rT} dC/dK`` and
    ``P(S_T > K_max) = -e^{rT} dC/dK`` from the fitted call slope at the
    edges.  Each tail is a power law in price (exponential in log price),
    ``f(x) = f_e (x / K_e)^{+-lambda - 1}``, with ``lambda`` set so the tail
    holds exactly that probability and the density is continuous at the
    edge (in the spirit of Figlewski's 2010 GEV tails).  The right-tail index
    is floored at ``min_tail_index`` so the mean exists (a warning is raised
    when the floor binds).  Extrapolating the smile instead (flat, linear
    vol) routinely creates negative density under a steep skew.

    Returns a dict with ``strike`` (non-uniform grid), ``density``
    (negative values clipped, normalised), ``cdf``, ``forward``,
    ``discount``, ``atm_vol``, ``smile`` (callable on strikes; flat beyond the
    quotes), the quote table with fitted vols, ``tail_mass`` (left, right),
    ``tail_index`` (left, right), ``mass_raw`` (total before clipping /
    renormalising, ~1 when the inputs are consistent), ``negative_mass``,
    ``mass_in_range`` and ``martingale_error`` (``E[S_T] / F - 1``; tails
    are a modelling choice, so this is small but not zero).
    """
    F, D = _fwd_disc(spot, T, r, q)
    T = float(T)
    K = np.asarray(strikes, dtype=float)
    C = np.asarray(calls, dtype=float)
    iv = implied_vol(C, K, F, T, D)
    ok = np.isfinite(iv)
    if ok.sum() < 4:
        raise ValueError("need at least four strikes with a valid implied vol")
    if ok.sum() < len(K):
        warnings.warn(
            f"{int((~ok).sum())} quotes outside no-arbitrage bounds were dropped",
            stacklevel=2,
        )
    k = np.log(K[ok] / F)
    w = None if weights is None else np.asarray(weights, float)[ok]
    smile = _Smile(k, iv[ok], w=w, smoothing=smoothing)
    kl, kr = float(K[ok].min()), float(K[ok].max())
    x = np.linspace(kl, kr, int(n_grid))
    h = x[1] - x[0]
    cg = black_price(F, x, T, smile(np.log(x / F)), D)
    raw = np.empty_like(cg)
    raw[1:-1] = (cg[2:] - 2 * cg[1:-1] + cg[:-2]) / h**2 / D
    # second-order one-sided second derivative at the ends
    raw[0] = (2 * cg[0] - 5 * cg[1] + 4 * cg[2] - cg[3]) / h**2 / D
    raw[-1] = (2 * cg[-1] - 5 * cg[-2] + 4 * cg[-3] - cg[-4]) / h**2 / D
    slope_l = (-3 * cg[0] + 4 * cg[1] - cg[2]) / (2 * h) / D
    slope_r = (3 * cg[-1] - 4 * cg[-2] + cg[-3]) / (2 * h) / D
    m_left = float(np.clip(1 + slope_l, 0, 1))
    m_right = float(np.clip(-slope_r, 0, 1))
    f_l, f_r = max(raw[0], 0.0), max(raw[-1], 0.0)

    xs, ys = [x], [raw]
    lam_l = lam_r = np.nan
    if m_left > tail_tol and f_l > 0:
        lam_l = f_l * kl / m_left
        # P(S_T < z) = m_left (z / kl)^lam
        z0 = kl * (tail_tol / m_left) ** (1 / lam_l)
        xl = np.geomspace(max(z0, 1e-12 * F), kl, 401)[:-1]
        xs.insert(0, xl)
        ys.insert(0, f_l * (xl / kl) ** (lam_l - 1))
    if m_right > tail_tol and f_r > 0:
        lam_r = f_r * kr / m_right
        if lam_r < min_tail_index:
            warnings.warn(
                f"right tail index {lam_r:.2f} floored at {min_tail_index}",
                stacklevel=2,
            )
            lam_r = float(min_tail_index)
            f_r = lam_r * m_right / kr
        z1 = kr * (m_right / tail_tol) ** (1 / lam_r)
        xr = np.geomspace(kr, min(z1, 1e3 * F), 401)[1:]
        xs.append(xr)
        ys.append(f_r * (xr / kr) ** (-lam_r - 1))
    grid = np.concatenate(xs)
    full = np.concatenate(ys)
    inside_mass = _trap(raw, x)
    mass_raw = inside_mass + m_left + m_right
    neg = max(0.0, -_trap(np.minimum(raw, 0), x))
    dens = np.maximum(full, 0)
    total = _trap(dens, grid)
    if total <= 0:
        raise ValueError("fitted density has no positive mass")
    dens = dens / total
    cdf = _cumtrap(dens, grid)
    mean = _trap(grid * dens, grid)
    inside = (grid >= kl) & (grid <= kr)
    quotes = pd.DataFrame(
        {"strike": K[ok], "call": C[ok], "iv": iv[ok], "iv_fit": smile(k)}
    )
    quotes["iv_resid"] = quotes["iv"] - quotes["iv_fit"]
    return {
        "strike": grid,
        "density": dens,
        "cdf": cdf,
        "forward": F,
        "discount": D,
        "spot": float(spot),
        "T": T,
        "atm_vol": float(smile(0.0)),
        "smile": lambda z: smile(np.log(np.asarray(z, float) / F)),
        "quotes": quotes,
        "tail_mass": (m_left, m_right),
        "tail_index": (float(lam_l), float(lam_r)),
        "mass_raw": float(mass_raw),
        "negative_mass": neg,
        "mass_in_range": float(_trap(dens[inside], grid[inside])),
        "martingale_error": float(mean / F - 1),
    }


def _trap(y, x):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _cumtrap(y, x):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    return np.clip(c / c[-1], 0, 1) if c[-1] > 0 else c


def lognormal_density(forward, T, vol, grid=None, n_grid=2001, width=6.0) -> dict:
    """Black benchmark: lognormal density of ``S_T`` with mean ``forward``."""
    T = _check_T(T)
    s = float(vol) * np.sqrt(T)
    if grid is None:
        grid = np.linspace(
            forward * np.exp(-width * s), forward * np.exp(width * s), n_grid
        )
    grid = np.asarray(grid, float)
    mu = np.log(forward) - 0.5 * s**2
    with np.errstate(divide="ignore"):
        dens = stats.lognorm.pdf(grid, s=s, scale=np.exp(mu))
    cdf = stats.lognorm.cdf(grid, s=s, scale=np.exp(mu))
    return {"strike": grid, "density": dens, "cdf": cdf, "forward": float(forward)}


def _mix_unpack(theta, F):
    a, c, b1, b2 = theta
    w = 1 / (1 + np.exp(-a))
    u = 1 / (1 + np.exp(-c))
    F1 = u * F / w
    F2 = (1 - u) * F / (1 - w)
    return w, F1, F2, np.exp(b1), np.exp(b2)


def _mix_calls(K, T, D, w, F1, F2, v1, v2):
    return w * black_price(F1, K, T, v1, D) + (1 - w) * black_price(F2, K, T, v2, D)


def lognormal_mixture(
    strikes, calls, spot, T, r=0.0, q=0.0, weights=None, n_starts=12, seed=0
) -> dict:
    """Two-lognormal mixture fitted to call prices (Bahra / Melick-Thomas).

    ``S_T ~ w LN(F1, v1) + (1 - w) LN(F2, v2)`` with each component's mean
    ``F_i`` and the exact forward constraint ``w F1 + (1 - w) F2 = F``.
    Fitted by least squares on prices scaled by the forward (vega-like
    ``weights`` optional) from ``n_starts`` random starts.  Component 1 is
    the one with the lower mean ("crash" state).  Returns the parameters,
    fitted prices, rmse in vol points, and ``density``/``cdf`` on a grid.
    """
    F, D = _fwd_disc(spot, T, r, q)
    T = float(T)
    K = np.asarray(strikes, dtype=float)
    C = np.asarray(calls, dtype=float)
    ok = np.isfinite(K) & np.isfinite(C)
    K, C = K[ok], C[ok]
    if len(K) < 5:
        raise ValueError("need at least five strikes for a 5-parameter mixture")
    wts = np.ones_like(K) if weights is None else np.asarray(weights, float)[ok]
    iv = implied_vol(C, K, F, T, D)
    base = float(np.nanmedian(iv)) if np.isfinite(iv).any() else 0.2

    def resid(theta):
        with np.errstate(all="ignore"):
            w, F1, F2, v1, v2 = _mix_unpack(theta, F)
            out = wts * (_mix_calls(K, T, D, w, F1, F2, v1, v2) - C) / F
        return np.where(np.isfinite(out), out, 1e3)

    rng = np.random.default_rng(seed)
    best = None
    for i in range(int(n_starts)):
        if i == 0:
            x0 = np.array([0.0, 0.0, np.log(base), np.log(base)])
        else:
            w0 = rng.uniform(0.05, 0.6)
            m1 = rng.uniform(0.7, 1.0)
            u0 = w0 * m1
            x0 = np.array(
                [
                    np.log(w0 / (1 - w0)),
                    np.log(u0 / (1 - u0)),
                    np.log(base * rng.uniform(0.7, 2.5)),
                    np.log(base * rng.uniform(0.4, 1.2)),
                ]
            )
        try:
            fit = optimize.least_squares(
                resid, x0, method="lm", xtol=1e-14, ftol=1e-14, max_nfev=4000
            )
        except (ValueError, FloatingPointError):
            continue
        if best is None or fit.cost < best.cost:
            best = fit
    if best is None:
        raise RuntimeError("mixture fit failed")
    w, F1, F2, v1, v2 = _mix_unpack(best.x, F)
    if F1 > F2:
        w, F1, F2, v1, v2 = 1 - w, F2, F1, v2, v1
    fitted = _mix_calls(K, T, D, w, F1, F2, v1, v2)
    fiv = implied_vol(fitted, K, F, T, D)
    rmse_vol = float(np.sqrt(np.nanmean((fiv - iv) ** 2)))
    sd = base * np.sqrt(T)
    grid = np.linspace(
        F * np.exp(-6 * max(sd, v1 * np.sqrt(T))),
        F * np.exp(6 * max(sd, v2 * np.sqrt(T))),
        2001,
    )
    dens = np.zeros_like(grid)
    cdf = np.zeros_like(grid)
    for wi, Fi, vi in ((w, F1, v1), (1 - w, F2, v2)):
        s = vi * np.sqrt(T)
        sc = np.exp(np.log(Fi) - 0.5 * s**2)
        dens += wi * stats.lognorm.pdf(grid, s=s, scale=sc)
        cdf += wi * stats.lognorm.cdf(grid, s=s, scale=sc)
    return {
        "weight": float(w),
        "means": (float(F1), float(F2)),
        "vols": (float(v1), float(v2)),
        "forward": F,
        "discount": D,
        "T": T,
        "fitted": pd.DataFrame(
            {"strike": K, "call": C, "fit": fitted, "iv": iv, "iv_fit": fiv}
        ),
        "rmse_price": float(np.sqrt(np.mean((fitted - C) ** 2))),
        "rmse_vol": rmse_vol,
        "strike": grid,
        "density": dens,
        "cdf": cdf,
    }


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------


def density_moments(rnd: dict, truncate=None) -> dict:
    """Moments of ``S_T`` and of ``ln(S_T / F)`` from a density grid.

    Higher moments are dominated by the extrapolated wings (beyond the
    quoted strikes nothing is observed), so ``truncate=(lo, hi)`` - or
    ``truncate="quoted"`` for the quoted strike range of a
    :func:`smoothed_density` result - computes them on the renormalised
    density inside that range; compare both before reading much into a
    kurtosis number.
    """
    x = np.asarray(rnd["strike"], float)
    p = np.asarray(rnd["density"], float)
    if truncate is not None:
        if isinstance(truncate, str):
            if truncate != "quoted" or "quotes" not in rnd:
                raise ValueError('truncate="quoted" needs a smoothed_density result')
            truncate = (rnd["quotes"]["strike"].min(), rnd["quotes"]["strike"].max())
        keep = (x >= truncate[0]) & (x <= truncate[1])
        if keep.sum() < 3:
            raise ValueError("truncation range holds fewer than three grid points")
        x, p = x[keep], p[keep]
    m = _trap(p, x)
    p = p / m
    mean = _trap(x * p, x)
    var = _trap((x - mean) ** 2 * p, x)
    sk = _trap((x - mean) ** 3 * p, x) / var**1.5
    ku = _trap((x - mean) ** 4 * p, x) / var**2 - 3
    F = rnd.get("forward", mean)
    keep = x > 0
    lx = np.log(x[keep] / F)
    lp = p[keep]
    lm = _trap(lx * lp, x[keep])
    lv = _trap((lx - lm) ** 2 * lp, x[keep])
    out = {
        "mass": m,
        "mean": mean,
        "std": float(np.sqrt(var)),
        "skew": sk,
        "excess_kurtosis": ku,
        "log_mean": lm,
        "log_std": float(np.sqrt(lv)),
        "log_skew": _trap((lx - lm) ** 3 * lp, x[keep]) / lv**1.5,
        "log_excess_kurtosis": _trap((lx - lm) ** 4 * lp, x[keep]) / lv**2 - 3,
    }
    if "T" in rnd:
        out["implied_vol_of_density"] = out["log_std"] / np.sqrt(rnd["T"])
    return out


def bkm_moments(strikes, spot, T, r=0.0, calls=None, puts=None) -> dict:
    """Bakshi-Kapadia-Madan model-free moments of the log return.

    Uses out-of-the-money calls (``K > spot``) and puts (``K < spot``) and
    trapezoid integration over the quoted strikes, so truncation and
    discreteness bias shrink with a wide, dense strip (feed the fine grid of
    :func:`smoothed_density` for best results).  Returns the risk-neutral
    variance, annualised volatility, skew and (non-excess) kurtosis of
    ``ln(S_T / S)``.
    """
    T = _check_T(T)
    K = np.asarray(strikes, dtype=float)
    S = float(spot)
    er = np.exp(r * T)
    C = None if calls is None else np.asarray(calls, float)
    P = None if puts is None else np.asarray(puts, float)
    if C is None and P is None:
        raise ValueError("pass calls and/or puts")
    if C is None:
        C = P + np.exp(-r * T) * (S * er - K)  # parity with zero dividends
    if P is None:
        P = C - np.exp(-r * T) * (S * er - K)
    order = np.argsort(K)
    K, C, P = K[order], C[order], P[order]
    up = K >= S
    dn = K <= S
    ku, cu = K[up], C[up]
    kd, pd_ = K[dn], P[dn]
    lu = np.log(ku / S)
    ld = np.log(S / kd)
    V = _trap(2 * (1 - lu) / ku**2 * cu, ku) + _trap(2 * (1 + ld) / kd**2 * pd_, kd)
    W = _trap((6 * lu - 3 * lu**2) / ku**2 * cu, ku) - _trap(
        (6 * ld + 3 * ld**2) / kd**2 * pd_, kd
    )
    X = _trap((12 * lu**2 - 4 * lu**3) / ku**2 * cu, ku) + _trap(
        (12 * ld**2 + 4 * ld**3) / kd**2 * pd_, kd
    )
    mu = er - 1 - er * V / 2 - er * W / 6 - er * X / 24
    var = er * V - mu**2
    skew = (er * W - 3 * mu * er * V + 2 * mu**3) / var**1.5
    kurt = (er * X - 4 * mu * er * W + 6 * er * mu**2 * V - 3 * mu**4) / var**2
    return {
        "mean": float(mu),
        "variance": float(var),
        "vol": float(np.sqrt(var / T)),
        "skew": float(skew),
        "kurtosis": float(kurt),
        "n_calls": int(up.sum()),
        "n_puts": int(dn.sum()),
    }


def _cdf_at(rnd, x):
    return np.interp(x, rnd["strike"], rnd["cdf"], left=0.0, right=1.0)


def tail_probabilities(
    rnd: dict, returns=(-0.3, -0.2, -0.1, 0.1, 0.2), relative_to="spot"
) -> pd.DataFrame:
    """Risk-neutral tail probabilities for simple-return thresholds.

    For a negative threshold ``x`` this is ``P(S_T < ref (1 + x))``; for a
    positive one ``P(S_T > ref (1 + x))``.  ``ref`` is the spot (default) or
    the forward.  The ``lognormal`` column is the same probability under
    Black at the density's ATM vol, and ``ratio`` how many times fatter the
    market's tail is.
    """
    ref = rnd["spot"] if relative_to == "spot" and "spot" in rnd else rnd["forward"]
    rows = []
    bench = None
    if "atm_vol" in rnd and "T" in rnd:
        bench = lognormal_density(rnd["forward"], rnd["T"], rnd["atm_vol"])
    for x in returns:
        level = ref * (1 + x)
        cd = float(_cdf_at(rnd, level))
        p = cd if x < 0 else 1 - cd
        row = {"return": x, "level": level, "side": "below" if x < 0 else "above"}
        row["probability"] = p
        if bench is not None:
            s = rnd["atm_vol"] * np.sqrt(rnd["T"])
            z = (np.log(level / rnd["forward"]) + 0.5 * s**2) / s
            pb = float(stats.norm.cdf(z)) if x < 0 else float(stats.norm.sf(z))
            row["lognormal"] = pb
            row["ratio"] = p / pb if pb > 0 else np.inf
        rows.append(row)
    return pd.DataFrame(rows)


def density_quantiles(rnd: dict, levels=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)):
    """Risk-neutral quantiles of ``S_T`` (and as returns vs spot/forward)."""
    x = np.asarray(rnd["strike"], float)
    c = np.asarray(rnd["cdf"], float)
    cu, idx = np.unique(c, return_index=True)
    xs = x[idx]
    ref = rnd.get("spot", rnd["forward"])
    rows = []
    for a in levels:
        qv = float(np.interp(a, cu, xs))
        rows.append({"level": a, "price": qv, "return": qv / ref - 1})
    return pd.DataFrame(rows)


def pit_evaluation(densities, realized, tail=0.05, ar=True) -> dict:
    """Backtest a sequence of densities with probability integral transforms.

    ``u_i = CDF_i(realized_i)`` should be iid uniform if the densities are
    the true (real-world) distributions.  Reports the PITs, the
    Kolmogorov-Smirnov test, Berkowitz's (2001) LR test of
    ``z = Phi^{-1}(u)`` against iid N(0, 1) (AR(1) mean/variance/
    autocorrelation, 3 d.o.f.; 2 d.o.f. if ``ar=False``), and the coverage of
    the ``tail`` quantile (observed share with ``u < tail`` with a Wilson CI
    and binomial p-value).  Overlapping horizons make the PITs autocorrelated;
    the AR term absorbs some of that, but p-values are then approximate.
    Risk-neutral densities typically fail with too many PITs in the middle
    and too few in the left tail (the variance and crash risk premia).
    """
    dens = list(densities)
    realized = np.asarray(realized, float)
    if len(dens) != len(realized):
        raise ValueError("one realised price per density")
    u = np.array([float(_cdf_at(d, y)) for d, y in zip(dens, realized)])
    n = len(u)
    if n < 5:
        raise ValueError("need at least five density/outcome pairs")
    eps = 1e-6
    z = stats.norm.ppf(np.clip(u, eps, 1 - eps))
    ks = stats.kstest(u, "uniform")

    def ll(mu, s2, rho, zz):
        if ar:
            y, x = zz[1:], zz[:-1]
            e = y - mu - rho * (x - mu)
            l1 = stats.norm.logpdf(
                zz[0], mu, np.sqrt(s2 / max(1 - rho**2, 1e-12))
            ).sum()
            return l1 + stats.norm.logpdf(e, 0, np.sqrt(s2)).sum()
        return stats.norm.logpdf(zz, mu, np.sqrt(s2)).sum()

    if ar:

        def nll(t):
            return -ll(t[0], np.exp(t[1]), np.tanh(t[2]), z)

        fit = optimize.minimize(nll, [z.mean(), np.log(z.var() + 1e-9), 0.0])
        mu, s2, rho = fit.x[0], np.exp(fit.x[1]), np.tanh(fit.x[2])
        dof = 3
    else:
        mu, s2, rho = z.mean(), z.var(), 0.0
        dof = 2
    lr = 2 * (ll(mu, s2, rho, z) - ll(0.0, 1.0, 0.0, z))
    hits = int((u < tail).sum())
    share = hits / n
    zc = stats.norm.ppf(0.975)
    den = 1 + zc**2 / n
    ctr = (share + zc**2 / (2 * n)) / den
    half = zc * np.sqrt(share * (1 - share) / n + zc**2 / (4 * n**2)) / den
    binom = stats.binomtest(hits, n, tail)
    return {
        "pit": u,
        "n": n,
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "berkowitz_lr": float(lr),
        "berkowitz_pvalue": float(stats.chi2.sf(lr, dof)),
        "z_mean": float(mu),
        "z_std": float(np.sqrt(s2)),
        "z_rho": float(rho),
        "tail": tail,
        "tail_hits": hits,
        "tail_share": share,
        "tail_ci": (float(ctr - half), float(ctr + half)),
        "tail_pvalue": float(binom.pvalue),
    }


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------


def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    return ax


def smile_plot(rnd: dict, ax=None):
    """Quoted implied vols vs the fitted smoothing spline."""
    ax = _ax(ax)
    qt = rnd["quotes"]
    x = np.linspace(qt["strike"].min(), qt["strike"].max(), 400)
    ax.plot(x, rnd["smile"](x), color="#1f4e79", lw=1.8, label="fitted smile")
    ax.scatter(qt["strike"], qt["iv"], s=18, color="#c0392b", zorder=3, label="quotes")
    ax.axvline(rnd["forward"], color="0.4", ls=":", lw=1, label="forward")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("strike")
    ax.set_ylabel("implied vol")
    ax.set_title("Implied volatility smile")
    ax.legend(fontsize=8)
    return ax


def density_plot(rnd: dict, mixture: dict | None = None, raw=None, ax=None):
    """Smoothed density vs the lognormal at ATM vol (plus mixture / raw BL)."""
    ax = _ax(ax)
    x = rnd["strike"]
    ax.plot(x, rnd["density"], color="#1f4e79", lw=2, label="smoothed RND")
    if "atm_vol" in rnd:
        ln = lognormal_density(rnd["forward"], rnd["T"], rnd["atm_vol"], grid=x)
        ax.plot(x, ln["density"], color="0.5", ls="--", lw=1.3, label="lognormal (ATM)")
    if mixture is not None:
        ax.plot(
            mixture["strike"],
            mixture["density"],
            color="#e67e22",
            lw=1.3,
            label=f"2-lognormal mix (w={mixture['weight']:.2f})",
        )
    if raw is not None:
        ax.scatter(raw["strike"], raw["density"], s=12, color="#c0392b", label="raw BL")
    ax.axvline(rnd["forward"], color="0.4", ls=":", lw=1)
    if "quotes" in rnd:
        for edge in (rnd["quotes"]["strike"].min(), rnd["quotes"]["strike"].max()):
            ax.axvline(edge, color="0.75", lw=0.8)
    ax.set_xlim(*np.interp([0.001, 0.999], rnd["cdf"], x))
    ax.set_xlabel("price at expiry")
    ax.set_ylabel("risk-neutral density")
    ax.set_title("Option-implied distribution (grey: quoted range; power-law tails)")
    ax.legend(fontsize=8)
    return ax


def tail_plot(rnd: dict, ax=None):
    """Left-tail CDF, market vs lognormal, on a log probability axis."""
    ax = _ax(ax)
    x = rnd["strike"]
    ref = rnd.get("spot", rnd["forward"])
    ret = x / ref - 1
    left = (rnd["cdf"] > 1e-5) & (x <= rnd["forward"])
    ax.semilogy(ret[left], rnd["cdf"][left], color="#1f4e79", lw=2, label="market")
    if "atm_vol" in rnd:
        ln = lognormal_density(rnd["forward"], rnd["T"], rnd["atm_vol"], grid=x)
        ax.semilogy(
            ret[left], ln["cdf"][left], color="0.5", ls="--", label="lognormal (ATM)"
        )
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("return to expiry")
    ax.set_ylim(bottom=1e-6)
    ax.set_ylabel("P(return below)")
    ax.set_title("Priced crash risk")
    ax.legend(fontsize=8)
    return ax


def pit_plot(pit: dict, bins=10, ax=None):
    """Histogram of PITs with the uniform band (binomial 95%)."""
    ax = _ax(ax)
    u = pit["pit"]
    n = len(u)
    ax.hist(u, bins=bins, range=(0, 1), color="#1f4e79", alpha=0.8, edgecolor="w")
    e = n / bins
    lo, hi = stats.binom.ppf([0.025, 0.975], n, 1 / bins)
    ax.axhline(e, color="k", lw=1)
    ax.axhspan(lo, hi, color="0.85", zorder=0)
    ax.set_xlabel("PIT u = CDF(realised)")
    ax.set_ylabel("count")
    ax.set_title(
        f"PIT backtest: Berkowitz p={pit['berkowitz_pvalue']:.3f}, "
        f"{pit['tail']:.0%}-tail hits {pit['tail_share']:.1%}"
    )
    return ax


def rnd_dashboard(
    strikes, calls, spot, T, r=0.0, q=0.0, mixture=True, pit: dict | None = None
):
    """Smile, density, tail CDF and a tail-probability table (or PITs)."""
    rnd = smoothed_density(strikes, calls, spot, T, r, q)
    mix = None
    if mixture:
        try:
            mix = lognormal_mixture(strikes, calls, spot, T, r, q)
        except (ValueError, RuntimeError):
            mix = None
    F, D = rnd["forward"], rnd["discount"]
    K = np.asarray(strikes, float)
    raw = breeden_litzenberger(K, np.asarray(calls, float), D)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    smile_plot(rnd, ax=axes[0, 0])
    density_plot(rnd, mix, raw, ax=axes[0, 1])
    tail_plot(rnd, ax=axes[1, 0])
    if pit is not None:
        pit_plot(pit, ax=axes[1, 1])
    else:
        ax = axes[1, 1]
        ax.axis("off")
        tp = tail_probabilities(rnd)
        mom = density_moments(rnd)
        mq = density_moments(rnd, truncate="quoted")
        txt = [f"forward {F:,.2f}   ATM vol {rnd['atm_vol']:.1%}   T {T:.2f}y", ""]
        txt.append(
            f"log-return skew {mom['log_skew']:+.2f}   "
            f"excess kurt {mom['log_excess_kurtosis']:+.2f}  (with wings)"
        )
        txt.append(
            f"log-return skew {mq['log_skew']:+.2f}   "
            f"excess kurt {mq['log_excess_kurtosis']:+.2f}  (quoted range)"
        )
        txt.append(
            f"mass in quoted range {rnd['mass_in_range']:.1%}   "
            f"negative mass {rnd['negative_mass']:.2%}"
        )
        txt.append(
            f"tail index left {rnd['tail_index'][0]:.1f}  right "
            f"{rnd['tail_index'][1]:.1f}   E[S_T]/F-1 {rnd['martingale_error']:+.1e}"
        )
        txt.append("")
        txt.append(f"{'move':>6} {'market':>9} {'lognorm':>9} {'ratio':>6}")
        for _, row in tp.iterrows():
            txt.append(
                f"{row['return']:>+6.0%} {row['probability']:>9.2%} "
                f"{row.get('lognormal', np.nan):>9.2%} {row.get('ratio', np.nan):>6.2f}"
            )
        ax.text(0, 1, "\n".join(txt), va="top", family="monospace", fontsize=10)
        ax.set_title("Risk-neutral tail probabilities")
    fig.suptitle("Option-implied risk-neutral density")
    fig.tight_layout()
    return fig
