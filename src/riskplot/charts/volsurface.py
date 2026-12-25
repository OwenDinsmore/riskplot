"""Implied volatility smiles and surfaces: SVI fits and static-arbitrage checks.

An option book quotes one implied volatility per (expiry, strike).  Risk work
needs a *surface* - a smooth, arbitrage-free ``sigma(k, T)`` to revalue
positions at strikes and expiries that do not trade, to read off the smile's
level, skew and curvature, and to know when the market (or a fitted model)
implies impossible prices.

Conventions
-----------
- ``k = log(K / F)`` is log forward-moneyness (``F`` the forward to expiry).
- ``w(k) = sigma(k)^2 * T`` is total implied variance.
- Prices are undiscounted-forward Black (1976) prices times a discount factor
  ``df``; with ``F = S exp((r - q) T)`` and ``df = exp(-r T)`` this is
  Black-Scholes-Merton with rate ``r`` and dividend yield ``q``.

SVI slices
----------
Each expiry is fitted with Gatheral's raw SVI parameterisation

``w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))``

using the Zeliade quasi-explicit method: for fixed ``(m, sigma)`` the model is
linear in ``(a, d, c) = (a, b rho sigma, b sigma)``, so the inner problem is a
small constrained least-squares fit and only ``(m, sigma)`` are searched
numerically.  The constraints ``b >= 0``, ``|rho| <= 1``, a non-negative
minimum variance ``a + b sigma sqrt(1 - rho^2) >= 0`` and the Rogers-Tehranchi
wing bound ``b (1 + |rho|) <= 4`` are imposed.

Static-arbitrage checks
-----------------------
- **Butterfly** (per slice): Durrleman's condition
  ``g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2 >= 0``.  The
  risk-neutral density of ``k`` is ``p(k) = g(k) / sqrt(2 pi w) *
  exp(-d2^2 / 2)``, so ``g < 0`` is a negative probability; the density should
  also integrate to one and reprice the forward (``E[e^k] = 1``).
- **Calendar** (across slices): total variance must not decrease with expiry at
  fixed ``k`` (slices may not cross).
- **Quotes** (model-free, :func:`check_quotes`): per expiry, call prices must
  be non-increasing in strike, with slopes in ``[-df, 0]``, and convex
  (butterfly spreads non-negative); across expiries, total variance at the same
  moneyness must not fall.

Main entry points
-----------------
- :func:`black_price`, :func:`implied_vol` (vectorised, robust bisection;
  NaN outside the no-arbitrage price bounds).
- :func:`fit_svi` -> :class:`SVISlice` (``.total_variance``, ``.implied_vol``,
  ``.g``, ``.density``, ``.butterfly_check``).
- :func:`fit_surface` -> :class:`VolSurface` (``.implied_vol(k, T)`` with
  total-variance interpolation in ``T``, ``.summary``, ``.calendar_check``).
- :func:`check_quotes` (model-free arbitrage screen of a quote table).
- Plots: :func:`smile_plot`, :func:`total_variance_plot`,
  :func:`density_plot`, :func:`term_structure_plot`, :func:`surface_heatmap`,
  :func:`vol_surface_dashboard`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "SVISlice",
    "VolSurface",
    "black_price",
    "check_quotes",
    "density_plot",
    "fit_surface",
    "fit_svi",
    "implied_vol",
    "smile_plot",
    "surface_heatmap",
    "term_structure_plot",
    "total_variance_plot",
    "vol_surface_dashboard",
]

_WING_BOUND = 4.0


# ---------------------------------------------------------------------------
# Black pricing and implied volatility
# ---------------------------------------------------------------------------


def _kind_sign(kind) -> np.ndarray:
    k = np.asarray(kind)
    if k.dtype.kind in "US" or k.dtype == object:
        low = np.char.lower(k.astype(str))
        ok = np.isin(low, ["call", "put", "c", "p"])
        if not ok.all():
            raise ValueError("kind must be 'call' or 'put'")
        return np.where(np.isin(low, ["call", "c"]), 1.0, -1.0)
    raise ValueError("kind must be 'call' or 'put'")


def black_price(forward, strike, T, vol, df=1.0, kind="call"):
    """Black (1976) option price ``df * E[(F_T - K)^+]`` (or the put).

    All arguments broadcast.  ``vol`` is annualised, ``T`` in years.
    """
    F, K, T, vol, df, sign = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (forward, strike, T, vol, df)),
        _kind_sign(kind),
    )
    if np.any(F <= 0) or np.any(K <= 0):
        raise ValueError("forward and strike must be positive")
    if np.any(T < 0) or np.any(vol < 0):
        raise ValueError("T and vol must be non-negative")
    sd = vol * np.sqrt(T)
    intrinsic = np.maximum(sign * (F - K), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sd**2) / sd
        d2 = d1 - sd
        p = sign * (F * stats.norm.cdf(sign * d1) - K * stats.norm.cdf(sign * d2))
    p = np.where(sd > 0, p, intrinsic)
    out = df * p
    return float(out) if out.ndim == 0 else out


def implied_vol(price, forward, strike, T, df=1.0, kind="call", tol=1e-10):
    """Black implied volatility by vectorised bisection on ``log(vol)``.

    Returns NaN where the price lies outside the no-arbitrage bounds
    ``df * (F - K)^+ <= C <= df * F`` (``df * (K - F)^+ <= P <= df * K``), or
    where ``T <= 0``.  Accurate to ``tol`` in vol.
    """
    P, F, K, T, df, sign = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (price, forward, strike, T, df)),
        _kind_sign(kind),
    )
    if np.any(F <= 0) or np.any(K <= 0):
        raise ValueError("forward and strike must be positive")
    p = P / df
    lower = np.maximum(sign * (F - K), 0.0)
    upper = np.where(sign > 0, F, K)
    ok = (T > 0) & np.isfinite(p) & (p > lower) & (p < upper)
    lo = np.full(P.shape, np.log(1e-8))
    hi = np.full(P.shape, np.log(20.0))
    Tsafe = np.where(T > 0, T, 1.0)
    Ks = np.where(ok, K, F)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        pm = black_price(
            F, Ks, Tsafe, np.exp(mid), 1.0, np.where(sign > 0, "call", "put")
        )
        too_high = pm > p
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
        if np.all(np.exp(hi) - np.exp(lo) < tol):
            break
    vol = np.exp(0.5 * (lo + hi))
    vol = np.where(ok, vol, np.nan)
    return float(vol) if vol.ndim == 0 else vol


# ---------------------------------------------------------------------------
# SVI slice
# ---------------------------------------------------------------------------


@dataclass
class SVISlice:
    """One raw-SVI expiry slice ``w(k) = a + b (rho (k-m) + sqrt((k-m)^2 + sigma^2))``."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    T: float = 1.0
    rmse_vol: float = float("nan")
    n_quotes: int = 0

    def __post_init__(self):
        if self.T <= 0:
            raise ValueError("T must be positive")
        if self.b < 0 or abs(self.rho) > 1 or self.sigma <= 0:
            raise ValueError("need b >= 0, |rho| <= 1, sigma > 0")

    @property
    def params(self) -> dict:
        return {
            "a": self.a,
            "b": self.b,
            "rho": self.rho,
            "m": self.m,
            "sigma": self.sigma,
        }

    def total_variance(self, k):
        k = np.asarray(k, dtype=float)
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def _derivs(self, k):
        k = np.asarray(k, dtype=float)
        x = k - self.m
        r = np.sqrt(x * x + self.sigma**2)
        w = self.a + self.b * (self.rho * x + r)
        w1 = self.b * (self.rho + x / r)
        w2 = self.b * self.sigma**2 / r**3
        return w, w1, w2

    def implied_vol(self, k):
        w = self.total_variance(k)
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.maximum(w, 0.0) / self.T)

    @property
    def min_variance(self) -> float:
        return self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2)

    @property
    def atm_vol(self) -> float:
        return float(self.implied_vol(0.0))

    @property
    def atm_skew(self) -> float:
        """``d sigma / d k`` at the money (vol points per unit log-moneyness)."""
        w, w1, _ = self._derivs(0.0)
        return float(w1 / (2.0 * np.sqrt(w * self.T))) if w > 0 else float("nan")

    @property
    def wing_slopes(self) -> tuple[float, float]:
        """Asymptotic total-variance slopes ``(b (1 - rho), b (1 + rho))``.

        Roger Lee's moment formula bounds each by 2 for finite moments; the
        Rogers-Tehranchi no-arbitrage bound is 4.
        """
        return self.b * (1 - self.rho), self.b * (1 + self.rho)

    def g(self, k):
        """Durrleman's butterfly function; negative values are arbitrage."""
        w, w1, w2 = self._derivs(k)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (
                (1 - np.asarray(k) * w1 / (2 * w)) ** 2
                - (w1**2 / 4) * (1 / w + 0.25)
                + w2 / 2
            )
        return np.where(w > 0, out, -np.inf)

    def density(self, k):
        """Risk-neutral density of ``k = log(K/F)`` implied by the slice."""
        k = np.asarray(k, dtype=float)
        w = self.total_variance(k)
        g = self.g(k)
        with np.errstate(divide="ignore", invalid="ignore"):
            sw = np.sqrt(w)
            d2 = -k / sw - sw / 2
            p = g / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2)
        return np.where(w > 0, p, np.nan)

    def butterfly_check(self, k_range=(-1.5, 1.5), n: int = 2001) -> dict:
        """Durrleman check on a grid; also density mass and forward repricing.

        The integrals use a grid of at least ``+/-15`` in ``k`` (SVI wings are
        linear in total variance, so the density has exponential tails).
        """
        kg = np.linspace(k_range[0], k_range[1], n)
        g = self.g(kg)
        bad = g < 0
        sd = np.sqrt(max(self.total_variance(0.0), 1e-12))
        half = max(15.0, 12 * sd) + abs(self.m)
        kw = np.linspace(min(k_range[0], -half), max(k_range[1], half), 60001)
        p = self.density(kw)
        p = np.where(np.isfinite(p), p, 0.0)
        mass = float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(kw)))
        fwd = float(
            np.sum(((p * np.exp(kw))[1:] + (p * np.exp(kw))[:-1]) / 2 * np.diff(kw))
        )
        return {
            "min_g": float(np.min(g)),
            "k_at_min_g": float(kg[np.argmin(g)]),
            "arbitrage": bool(bad.any() or self.min_variance < 0),
            "violation_ranges": _ranges(kg, bad),
            "density_mass": mass,
            "forward_ratio": fwd,
        }


def _ranges(x: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    out = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((float(x[i]), float(x[j])))
            i = j + 1
        else:
            i += 1
    return out


def _inner_fit(y, w, wt, sig, wmax):
    """Fit ``w = a + d y + c sqrt(y^2+1)`` under the SVI constraints."""
    z = np.sqrt(y * y + 1.0)
    X = np.column_stack([np.ones_like(y), y, z])
    sw = np.sqrt(wt)
    sol, *_ = np.linalg.lstsq(X * sw[:, None], w * sw, rcond=None)

    def feasible(v, eps=1e-12):
        a, d, c = v
        return (
            c >= -eps
            and abs(d) <= c + eps
            and c + abs(d) <= _WING_BOUND * sig + eps
            and a + np.sqrt(max(c * c - d * d, 0.0)) >= -eps
        )

    if not feasible(sol):
        # The wing constraints are linear: enumerate active sets exactly (the
        # problem is a convex QP, so the best feasible KKT point is optimal).
        Xw = X * sw[:, None]
        yw = w * sw
        H = Xw.T @ Xw
        h = Xw.T @ yw
        E_all = np.array([[0, -1, 1], [0, 1, 1], [0, -1, -1], [0, 1, -1]], float)
        f_all = np.array([0.0, 0.0, -_WING_BOUND * sig, -_WING_BOUND * sig])
        best_v, best_sse = None, np.inf
        for mask in range(1, 16):
            act = [i for i in range(4) if mask >> i & 1]
            E, f = E_all[act], f_all[act]
            na = len(act)
            KKT = np.block([[2 * H, E.T], [E, np.zeros((na, na))]])
            rhs = np.concatenate([2 * h, f])
            v = np.linalg.lstsq(KKT, rhs, rcond=None)[0][:3]
            if np.max(np.abs(E @ v - f)) > 1e-9 or not feasible(v, 1e-9):
                continue
            r = X @ v - w
            sse = float(np.sum(wt * r * r))
            if sse < best_sse:
                best_v, best_sse = v, sse
        if best_v is not None:
            sol = best_v

    if not feasible(sol, 1e-9):

        def obj(v):
            r = X @ v - w
            return float(np.sum(wt * r * r))

        def jac(v):
            r = X @ v - w
            return 2 * X.T @ (wt * r)

        cons = [
            {"type": "ineq", "fun": lambda v: v[2] - v[1]},
            {"type": "ineq", "fun": lambda v: v[2] + v[1]},
            {"type": "ineq", "fun": lambda v: _WING_BOUND * sig - v[2] - v[1]},
            {"type": "ineq", "fun": lambda v: _WING_BOUND * sig - v[2] + v[1]},
            {
                "type": "ineq",
                "fun": lambda v: v[0] + np.sqrt(max(v[2] ** 2 - v[1] ** 2, 0.0)),
            },
        ]
        c0 = min(max(sol[2], 1e-6), _WING_BOUND * sig / 2)
        d0 = float(np.clip(sol[1], -0.9 * c0, 0.9 * c0))
        x0 = np.array([max(float(np.min(w)) - c0, 0.0), d0, c0])
        res = optimize.minimize(
            obj,
            x0,
            jac=jac,
            method="SLSQP",
            constraints=cons,
            bounds=[(-wmax, wmax), (None, None), (0.0, None)],
            options={"maxiter": 200, "ftol": 1e-14},
        )
        sol = res.x
    a, d, c = (float(x) for x in sol)
    # project solver round-off back onto the feasible set
    c = max(c, 0.0)
    d = float(np.clip(d, -c, c))
    excess = (c + abs(d)) / (_WING_BOUND * sig)
    if excess > 1:
        c, d = c / excess, d / excess
    a = max(a, -np.sqrt(max(c * c - d * d, 0.0)))
    r = X @ np.array([a, d, c]) - w
    return np.array([a, d, c]), float(np.sum(wt * r * r))


def fit_svi(
    k,
    vol,
    T: float,
    weights=None,
    n_starts: int = 3,
) -> SVISlice:
    """Fit a raw-SVI slice to implied vols at log-moneyness ``k``.

    Parameters
    ----------
    k, vol : array-like
        Log forward-moneyness ``log(K/F)`` and implied vols (annualised).
        Non-finite pairs are dropped; at least five quotes are needed.
    T : float
        Expiry in years.
    weights : array-like, optional
        Non-negative weights on the squared total-variance errors (e.g. vega
        or inverse bid-ask width).  Defaults to equal weights.
    n_starts : int
        Number of best coarse-grid ``(m, sigma)`` points polished with
        Nelder-Mead (the grid has ``3 * n_starts`` values of ``m``).
    """
    k = np.asarray(k, dtype=float).ravel()
    vol = np.asarray(vol, dtype=float).ravel()
    if k.shape != vol.shape:
        raise ValueError("k and vol must have the same length")
    if T is None or not np.isfinite(T) or T <= 0:
        raise ValueError("T must be positive")
    wt = np.ones_like(k) if weights is None else np.asarray(weights, float).ravel()
    if wt.shape != k.shape:
        raise ValueError("weights must match k")
    ok = np.isfinite(k) & np.isfinite(vol) & (vol > 0) & np.isfinite(wt) & (wt >= 0)
    k, vol, wt = k[ok], vol[ok], wt[ok]
    if len(k) < 5:
        raise ValueError("need at least 5 finite quotes to fit SVI")
    if wt.sum() <= 0:
        raise ValueError("weights must not all be zero")
    wt = wt / wt.mean()
    w = vol**2 * T
    wmax = float(np.max(w)) * 10 + 1.0
    span = float(np.ptp(k)) or 1.0

    def outer(p):
        m, ls = p
        sig = float(np.exp(ls))
        y = (k - m) / sig
        _, sse = _inner_fit(y, w, wt, sig, wmax)
        return sse

    # coarse grid over (m, log sigma), then a Nelder-Mead polish from the best
    # few grid points
    ms = np.linspace(k.min(), k.max(), max(int(n_starts), 1) * 3)
    lss = np.log(np.geomspace(max(0.01 * span, 1e-3), 2.0 * span, 8))
    grid = sorted(
        ((outer((m0, l0)), m0, l0) for m0 in ms for l0 in lss), key=lambda t: t[0]
    )
    best = None
    for _, m0, l0 in grid[: max(int(n_starts), 1)]:
        res = optimize.minimize(
            outer,
            [m0, l0],
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-15, "maxiter": 600},
        )
        if best is None or res.fun < best.fun:
            best = res
    m, ls = best.x
    sig = float(np.exp(np.clip(ls, np.log(1e-6), np.log(10.0))))
    (a, d, c), _ = _inner_fit((k - m) / sig, w, wt, sig, wmax)
    b = c / sig
    rho = d / c if c > 0 else 0.0
    sl = SVISlice(float(a), float(b), float(np.clip(rho, -1, 1)), float(m), sig, T)
    resid = sl.implied_vol(k) - vol
    sl.rmse_vol = float(np.sqrt(np.mean(resid**2)))
    sl.n_quotes = int(len(k))
    return sl


# ---------------------------------------------------------------------------
# quotes -> surface
# ---------------------------------------------------------------------------


def _prepare_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(quotes, pd.DataFrame):
        raise TypeError("quotes must be a DataFrame")
    q = quotes.copy()
    for col in ("T", "strike", "forward"):
        if col not in q.columns:
            raise ValueError(f"quotes need a '{col}' column")
    if "df" not in q.columns:
        q["df"] = 1.0
    if "iv" not in q.columns:
        if "price" not in q.columns:
            raise ValueError("quotes need an 'iv' or a 'price' column")
        kind = q["kind"] if "kind" in q.columns else "call"
        q["iv"] = implied_vol(
            q["price"].to_numpy(float),
            q["forward"].to_numpy(float),
            q["strike"].to_numpy(float),
            q["T"].to_numpy(float),
            q["df"].to_numpy(float),
            np.asarray(kind if not isinstance(kind, str) else [kind] * len(q)),
        )
    q = q[(q["T"] > 0) & (q["strike"] > 0) & (q["forward"] > 0)]
    q["k"] = np.log(q["strike"] / q["forward"])
    q["w"] = q["iv"] ** 2 * q["T"]
    return q.sort_values(["T", "strike"]).reset_index(drop=True)


@dataclass
class VolSurface:
    """A set of SVI slices with total-variance interpolation in expiry."""

    slices: list[SVISlice]
    quotes: pd.DataFrame = field(default_factory=pd.DataFrame)
    skipped: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.slices:
            raise ValueError("a surface needs at least one slice")
        self.slices = sorted(self.slices, key=lambda s: s.T)

    @property
    def expiries(self) -> np.ndarray:
        return np.array([s.T for s in self.slices])

    def total_variance(self, k, T):
        """Total variance at ``(k, T)``, linear in ``T`` between slices.

        Before the first slice ``w`` is scaled proportionally to ``T``; past
        the last it is extended with the last slice's ``w / T``.  Linear
        interpolation of non-crossing slices keeps the surface free of
        calendar arbitrage.
        """
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        Ts = self.expiries
        W = np.stack([s.total_variance(k) for s in self.slices])  # (n, ...)
        if len(Ts) == 1:
            out = W[0] * T / Ts[0]
        else:
            i = np.clip(np.searchsorted(Ts, T) - 1, 0, len(Ts) - 2)
            T0, T1 = Ts[i], Ts[i + 1]
            W0 = np.take_along_axis(W, i[None, ...], 0)[0]
            W1 = np.take_along_axis(W, (i + 1)[None, ...], 0)[0]
            lam = (T - T0) / (T1 - T0)
            out = (1 - lam) * W0 + lam * W1
            out = np.where(T <= Ts[0], W[0] * T / Ts[0], out)
            out = np.where(T >= Ts[-1], W[-1] * T / Ts[-1], out)
        return float(out) if out.ndim == 0 else out

    def implied_vol(self, k, T):
        w = np.asarray(self.total_variance(k, T), float)
        T = np.broadcast_to(np.asarray(T, float), w.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.sqrt(np.maximum(w, 0) / T)
        return float(v) if v.ndim == 0 else v

    def calendar_check(self, k_range=(-1.5, 1.5), n: int = 601) -> pd.DataFrame:
        """Where consecutive slices cross (total variance falls with expiry)."""
        kg = np.linspace(k_range[0], k_range[1], n)
        rows = []
        for s1, s2 in zip(self.slices[:-1], self.slices[1:]):
            diff = s2.total_variance(kg) - s1.total_variance(kg)
            bad = diff < -1e-12
            rows.append(
                {
                    "T1": s1.T,
                    "T2": s2.T,
                    "min_dw": float(diff.min()),
                    "k_at_min": float(kg[np.argmin(diff)]),
                    "arbitrage": bool(bad.any()),
                    "violation_ranges": _ranges(kg, bad),
                }
            )
        return pd.DataFrame(
            rows,
            columns=["T1", "T2", "min_dw", "k_at_min", "arbitrage", "violation_ranges"],
        )

    @property
    def summary(self) -> pd.DataFrame:
        rows = []
        for s in self.slices:
            bf = s.butterfly_check()
            lw, rw = s.wing_slopes
            rows.append(
                {
                    "T": s.T,
                    "n_quotes": s.n_quotes,
                    "atm_vol": s.atm_vol,
                    "atm_skew": s.atm_skew,
                    "rmse_vol": s.rmse_vol,
                    **s.params,
                    "left_wing": lw,
                    "right_wing": rw,
                    "min_g": bf["min_g"],
                    "butterfly_arb": bf["arbitrage"],
                    "density_mass": bf["density_mass"],
                }
            )
        df = pd.DataFrame(rows).set_index("T")
        cal = self.calendar_check()
        df["calendar_arb_next"] = False
        for _, r in cal.iterrows():
            df.loc[r["T1"], "calendar_arb_next"] = bool(r["arbitrage"])
        return df


def fit_surface(quotes: pd.DataFrame, weights: str | None = None) -> VolSurface:
    """Fit one SVI slice per expiry of a quote table.

    ``quotes`` needs columns ``T`` (years), ``strike``, ``forward`` and either
    ``iv`` or ``price`` (with optional ``kind`` = call/put and ``df``).  Prices
    are inverted with :func:`implied_vol`.  ``weights`` may name a column of
    fit weights (e.g. ``"vega"``).  Expiries with fewer than five usable quotes
    are skipped and listed in ``VolSurface.skipped``.
    """
    q = _prepare_quotes(quotes)
    if weights is not None and weights not in q.columns:
        raise ValueError(f"weights column '{weights}' not in quotes")
    slices, skipped = [], {}
    for T, g in q.groupby("T", sort=True):
        g = g[np.isfinite(g["iv"])]
        if len(g) < 5:
            skipped[float(T)] = f"only {len(g)} usable quotes"
            continue
        wts = None if weights is None else g[weights].to_numpy(float)
        slices.append(fit_svi(g["k"], g["iv"], float(T), weights=wts))
    if not slices:
        raise ValueError("no expiry had enough usable quotes")
    return VolSurface(slices, q, skipped)


def check_quotes(quotes: pd.DataFrame, tol: float = 1e-10) -> pd.DataFrame:
    """Model-free static-arbitrage screen of a quote table.

    Converts every quote to an undiscounted normalised call price
    ``c = C / (df F)`` on strike ``x = K / F`` and flags, per expiry:

    - ``monotonic``: call price rising with strike, or a slope below ``-1``
      (a call spread worth more than its maximum payoff);
    - ``butterfly``: a negative butterfly (non-convex prices);

    and, across expiries, ``calendar``: total variance at the same
    log-moneyness falling with expiry (checked by linear interpolation in
    ``k`` within the overlapping range of consecutive expiries).

    Returns one row per violation with the expiry, the strikes involved and
    the size of the breach; empty means no arbitrage was found.
    """
    q = _prepare_quotes(quotes)
    rows = []
    for T, g in q.groupby("T", sort=True):
        g = g[np.isfinite(g["iv"])].drop_duplicates("strike")
        if len(g) < 2:
            continue
        x = (g["strike"] / g["forward"]).to_numpy()
        c = black_price(1.0, x, float(T), g["iv"].to_numpy(), 1.0, "call")
        Ks = g["strike"].to_numpy()
        slope = np.diff(c) / np.diff(x)
        for i, s in enumerate(slope):
            if s > tol or s < -1 - tol:
                rows.append(
                    {
                        "type": "monotonic",
                        "T": float(T),
                        "strikes": (Ks[i], Ks[i + 1]),
                        "size": float(s if s > 0 else -1 - s),
                    }
                )
        for i in range(1, len(x) - 1):
            ds = slope[i] - slope[i - 1]
            if ds < -tol:
                # butterfly value per unit of the middle strike spacing
                rows.append(
                    {
                        "type": "butterfly",
                        "T": float(T),
                        "strikes": (Ks[i - 1], Ks[i], Ks[i + 1]),
                        "size": float(-ds),
                    }
                )
    groups = [(T, g.sort_values("k")) for T, g in q.groupby("T", sort=True)]
    for (T1, g1), (T2, g2) in zip(groups[:-1], groups[1:]):
        g1 = g1[np.isfinite(g1["w"])]
        g2 = g2[np.isfinite(g2["w"])]
        if len(g1) < 2 or len(g2) < 2:
            continue
        lo = max(g1["k"].min(), g2["k"].min())
        hi = min(g1["k"].max(), g2["k"].max())
        ks = np.union1d(g1["k"], g2["k"])
        ks = ks[(ks >= lo) & (ks <= hi)]
        if len(ks) == 0:
            continue
        w1 = np.interp(ks, g1["k"], g1["w"])
        w2 = np.interp(ks, g2["k"], g2["w"])
        for kk, a, b in zip(ks, w1, w2):
            if b < a - tol:
                rows.append(
                    {
                        "type": "calendar",
                        "T": (float(T1), float(T2)),
                        "strikes": (float(kk),),
                        "size": float(a - b),
                    }
                )
    return pd.DataFrame(rows, columns=["type", "T", "strikes", "size"])


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _colors(n):
    cmap = plt.get_cmap("viridis")
    return [cmap(x) for x in np.linspace(0.05, 0.9, max(n, 1))]


def _k_grid(surface: VolSurface, pad: float = 0.1, n: int = 300):
    q = surface.quotes
    if len(q) and np.isfinite(q["k"]).any():
        lo, hi = float(q["k"].min()), float(q["k"].max())
    else:
        lo, hi = -0.5, 0.5
    span = hi - lo or 1.0
    return np.linspace(lo - pad * span, hi + pad * span, n)


def smile_plot(surface: VolSurface, expiries=None, ax=None, title=None):
    """Quoted vs fitted implied vol by log-moneyness, one line per expiry."""
    fig, ax = _get_ax(ax)
    sl = surface.slices
    if expiries is not None:
        want = np.atleast_1d(expiries)
        sl = [s for s in sl if np.any(np.isclose(s.T, want))]
    kg = _k_grid(surface)
    for s, col in zip(sl, _colors(len(sl))):
        ax.plot(kg, s.implied_vol(kg), color=col, lw=1.6, label=f"T={s.T:.2f}")
        if len(surface.quotes):
            g = surface.quotes[np.isclose(surface.quotes["T"], s.T)]
            ax.scatter(g["k"], g["iv"], color=col, s=14, zorder=3)
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("log-moneyness k = log(K/F)")
    ax.set_ylabel("implied vol")
    ax.set_title(title or "Volatility smiles: quotes (dots) vs SVI")
    ax.legend(fontsize=8, ncol=2)
    return fig, ax


def total_variance_plot(surface: VolSurface, ax=None, title=None):
    """Total variance by expiry; crossings (calendar arbitrage) are marked."""
    fig, ax = _get_ax(ax)
    kg = _k_grid(surface)
    for s, col in zip(surface.slices, _colors(len(surface.slices))):
        ax.plot(kg, s.total_variance(kg), color=col, lw=1.5, label=f"T={s.T:.2f}")
    for s1, s2 in zip(surface.slices[:-1], surface.slices[1:]):
        bad = s2.total_variance(kg) < s1.total_variance(kg)
        if bad.any():
            ax.scatter(kg[bad], s2.total_variance(kg[bad]), color="red", s=6, zorder=4)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("total variance w = sigma^2 T")
    ax.set_title(title or "Total variance (red: calendar arbitrage)")
    ax.legend(fontsize=8, ncol=2)
    return fig, ax


def density_plot(surface: VolSurface, expiries=None, ax=None, title=None):
    """Risk-neutral densities of ``k``; negative regions (butterfly arb) shaded."""
    fig, ax = _get_ax(ax)
    sl = surface.slices
    if expiries is not None:
        want = np.atleast_1d(expiries)
        sl = [s for s in sl if np.any(np.isclose(s.T, want))]
    kg = _k_grid(surface, pad=0.3, n=600)
    for s, col in zip(sl, _colors(len(sl))):
        p = s.density(kg)
        ax.plot(kg, p, color=col, lw=1.4, label=f"T={s.T:.2f}")
        neg = p < 0
        if neg.any():
            ax.fill_between(kg, p, 0, where=neg, color="red", alpha=0.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("density")
    ax.set_title(title or "Implied risk-neutral densities (red: negative)")
    ax.legend(fontsize=8, ncol=2)
    return fig, ax


def term_structure_plot(surface: VolSurface, ax=None, title=None):
    """ATM vol (left axis) and ATM skew (right axis) against expiry."""
    fig, ax = _get_ax(ax)
    T = surface.expiries
    atm = [s.atm_vol for s in surface.slices]
    skew = [s.atm_skew for s in surface.slices]
    ax.plot(T, atm, "o-", color="C0", label="ATM vol")
    ax.set_xlabel("expiry (years)")
    ax.set_ylabel("ATM implied vol", color="C0")
    ax2 = ax.twinx()
    ax2.plot(T, skew, "s--", color="C3", label="ATM skew")
    ax2.axhline(0, color="C3", lw=0.5, ls=":")
    ax2.set_ylabel("ATM skew d sigma / dk", color="C3")
    ax.set_title(title or "ATM term structure and skew")
    return fig, ax


def surface_heatmap(surface: VolSurface, n_T: int = 60, ax=None, title=None):
    """Implied vol over (k, T) from the interpolated surface."""
    fig, ax = _get_ax(ax)
    kg = _k_grid(surface, n=120)
    Ts = np.linspace(surface.expiries[0], surface.expiries[-1], n_T)
    if surface.expiries[0] == surface.expiries[-1]:
        Ts = np.array([surface.expiries[0] * 0.5, surface.expiries[0]])
    KK, TT = np.meshgrid(kg, Ts)
    V = surface.implied_vol(KK, TT)
    cs = ax.contourf(KK, TT, V, levels=20, cmap="magma")
    fig.colorbar(cs, ax=ax, label="implied vol")
    for t in surface.expiries:
        ax.axhline(t, color="white", lw=0.5, alpha=0.6)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("expiry (years)")
    ax.set_title(title or "Implied volatility surface")
    return fig, ax


def vol_surface_dashboard(surface: VolSurface, figsize=(14, 9)):
    """Smiles, total variance, densities and term structure in one figure."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    smile_plot(surface, ax=axes[0, 0])
    total_variance_plot(surface, ax=axes[0, 1])
    density_plot(surface, ax=axes[1, 0])
    term_structure_plot(surface, ax=axes[1, 1])
    summ = surface.summary
    n_bf = int(summ["butterfly_arb"].sum())
    n_cal = int(summ["calendar_arb_next"].sum())
    fig.suptitle(
        f"Vol surface: {len(summ)} expiries, mean fit RMSE "
        f"{summ['rmse_vol'].mean() * 100:.2f} vol pts, "
        f"{n_bf} butterfly / {n_cal} calendar arbitrage flags"
    )
    fig.tight_layout()
    return fig, axes
