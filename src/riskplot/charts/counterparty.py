"""Counterparty credit exposure: EE/PFE profiles, collateral, netting and CVA.

A derivatives book with one counterparty loses money only if the counterparty
defaults *while the book is worth something to us*.  Counterparty credit risk
work therefore starts from simulated mark-to-market (MtM) paths of every trade
and asks: how much could we lose, when, after netting and collateral, and what
is that worth today given the counterparty's credit spread?

Conventions
-----------
- ``times`` is a 1-D, strictly increasing grid in years (usually starting at
  0).  MtM arrays are ``(n_paths, n_times)`` and are valued from *our* side:
  positive means the counterparty owes us.
- Exposure is ``E(t) = max(V(t) - C(t), 0)`` where ``V`` is the netting-set
  value and ``C`` the collateral we hold (negative if we posted).  Negative
  exposure ``NE(t) = max(C(t) - V(t), 0)`` is what the counterparty would lose
  if *we* defaulted (used for DVA).
- Exposure profiles are *undiscounted* expectations across paths:
  EE (expected exposure), ENE (expected negative exposure), PFE_q (q-quantile
  of exposure).  EPE is the time-weighted average of EE, and Basel effective
  EE is EE made non-decreasing; EEPE is its average over the first year (or
  the horizon if shorter).  Regulatory EAD under the IMM is ``1.4 * EEPE``.

Collateral (:class:`CSA`)
-------------------------
The collateral balance is updated at every grid date towards the target
``max(V - H, 0) - max(-V - H_own, 0) + IA`` (one-way CSAs drop the second
term), but only when the move is at least the minimum transfer amount (MTA).
Collateral *available* at ``t`` is the balance from ``t - MPoR`` (the margin
period of risk): the last date at which the defaulting counterparty still
posted.  The lookback rounds down to the grid, which is conservative; use a
grid that is fine relative to the MPoR.

CVA
---
With a flat CDS-implied hazard ``lambda = s / (1 - R)`` the unilateral CVA is

``CVA = (1 - R) sum_i E[D(t_i) * E_bar_i * (S(t_{i-1}) - S(t_i))]``

with ``E_bar_i`` the average of the exposure at the bucket's two end points.
Under independence this is ``(1 - R) sum_i DEE_bar_i * PD_i``.  Wrong-way risk
follows Hull & White (2012): the path-wise hazard is
``lambda_p(t) = exp(a(t) + b * z_p(t))`` with ``z`` the standardised
counterparty value; ``a(t)`` is calibrated date by date so that the average
survival across paths still matches the market curve.  ``b > 0`` is wrong-way
risk (default is likelier when we are owed more), ``b < 0`` right-way.

Allocation
----------
Path-wise exposure of a netting set is split pro rata to each trade's share
of the set value (``E_i = E * V_i / V``).  Without collateral this is exactly
the Euler (marginal) allocation ``E[V_i 1{V > 0}]``; in every case the trade
contributions add up exactly to the set EE and CVA.  Incremental CVA (the CVA
change from removing a trade, collateral recomputed) is reported alongside.

Simulators
----------
:class:`HullWhite` (flat initial forward curve, fits today's discount curve
exactly) and :class:`Vasicek` short-rate models with exact transitions and
closed-form zero-coupon bonds; :func:`swap_values` revalues a vanilla fixed /
floating swap on every path (exposure profile with the classic hump), and
:func:`simulate_fx_forward` an FX forward under GBM, for which
:func:`fx_forward_exposure` gives closed-form EE and PFE to check simulations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "CSA",
    "HullWhite",
    "Vasicek",
    "swap_schedule",
    "simulation_grid",
    "par_swap_rate",
    "swap_values",
    "simulate_fx_forward",
    "fx_forward_exposure",
    "discount_factors",
    "collateral_balance",
    "exposure_paths",
    "ExposureProfile",
    "exposure_profile",
    "hazard_from_spread",
    "CVAResult",
    "cva",
    "dva",
    "CounterpartyBook",
    "exposure_profile_plot",
    "exposure_paths_plot",
    "collateral_plot",
    "cva_buckets_plot",
    "contribution_plot",
    "counterparty_dashboard",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _times(times) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("times must be a 1-D grid with at least two dates")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("times must be finite and strictly increasing")
    if t[0] < 0:
        raise ValueError("times must be non-negative")
    return t


def _paths(values, n_times: int, name: str = "values") -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        v = v[None, :]
    if v.ndim != 2 or v.shape[1] != n_times:
        raise ValueError(f"{name} must be (n_paths, n_times) with n_times={n_times}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} contains non-finite values")
    return v


def _rng(seed):
    return (
        seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    )


def _normals(rng, n_paths: int, n_steps: int, antithetic: bool) -> np.ndarray:
    if antithetic:
        half = (n_paths + 1) // 2
        z = rng.standard_normal((half, n_steps))
        return np.vstack([z, -z])[:n_paths]
    return rng.standard_normal((n_paths, n_steps))


def _time_average(x: np.ndarray, t: np.ndarray, horizon: float | None = None) -> float:
    """Right-point time-weighted average of ``x`` over ``(t0, horizon]``."""
    dt = np.diff(t)
    xs = x[1:]
    if horizon is not None:
        end = t[0] + horizon
        keep = t[1:] <= end + 1e-12
        if not keep.any():
            return float(x[1]) if len(x) > 1 else float(x[0])
        dt, xs = dt[keep], xs[keep]
    return float(np.sum(xs * dt) / np.sum(dt))


# ---------------------------------------------------------------------------
# short-rate models
# ---------------------------------------------------------------------------


def _B(kappa, tau):
    return (1.0 - np.exp(-kappa * tau)) / kappa


@dataclass
class HullWhite:
    """One-factor Hull-White model fitted to a flat initial forward curve ``f0``.

    ``r(t) = x(t) + alpha(t)`` with ``dx = -kappa x dt + sigma dW`` and
    ``alpha(t) = f0 + sigma^2 / (2 kappa^2) (1 - exp(-kappa t))^2``, so the
    model reprices ``P(0, T) = exp(-f0 T)`` exactly.
    """

    kappa: float = 0.05
    sigma: float = 0.01
    f0: float = 0.03

    def __post_init__(self):
        if self.kappa <= 0 or self.sigma < 0:
            raise ValueError("kappa must be > 0 and sigma >= 0")

    def zcb0(self, T):
        return np.exp(-self.f0 * np.asarray(T, dtype=float))

    def alpha(self, t):
        t = np.asarray(t, dtype=float)
        k, s = self.kappa, self.sigma
        return self.f0 + s**2 / (2 * k**2) * (1 - np.exp(-k * t)) ** 2

    def zcb(self, t, T, r):
        """``P(t, T)`` given short rate(s) ``r`` at ``t``."""
        k, s = self.kappa, self.sigma
        B = _B(k, T - t)
        lnA = (
            -self.f0 * (T - t)
            + B * self.f0
            - s**2 / (4 * k) * (1 - np.exp(-2 * k * t)) * B**2
        )
        return np.exp(lnA - B * np.asarray(r, dtype=float))

    def simulate(self, times, n_paths: int = 2000, seed=None, antithetic: bool = True):
        """Exact simulation of the short rate on ``times`` -> ``(n_paths, n_times)``."""
        t = _times(times)
        k, s = self.kappa, self.sigma
        rng = _rng(seed)
        x = np.zeros((n_paths, len(t)))
        if t[0] > 0:
            sd0 = s * np.sqrt((1 - np.exp(-2 * k * t[0])) / (2 * k))
            x[:, 0] = sd0 * _normals(rng, n_paths, 1, antithetic)[:, 0]
        z = _normals(rng, n_paths, len(t) - 1, antithetic)
        for i, dt in enumerate(np.diff(t)):
            e = np.exp(-k * dt)
            x[:, i + 1] = x[:, i] * e + s * np.sqrt((1 - e**2) / (2 * k)) * z[:, i]
        return x + self.alpha(t)[None, :]


@dataclass
class Vasicek:
    """Vasicek short rate ``dr = kappa (theta - r) dt + sigma dW`` from ``r0``."""

    kappa: float = 0.1
    theta: float = 0.03
    sigma: float = 0.01
    r0: float = 0.03

    def __post_init__(self):
        if self.kappa <= 0 or self.sigma < 0:
            raise ValueError("kappa must be > 0 and sigma >= 0")

    def zcb(self, t, T, r):
        k, s = self.kappa, self.sigma
        tau = np.asarray(T, dtype=float) - np.asarray(t, dtype=float)
        B = _B(k, tau)
        lnA = (self.theta - s**2 / (2 * k**2)) * (B - tau) - s**2 * B**2 / (4 * k)
        return np.exp(lnA - B * np.asarray(r, dtype=float))

    def zcb0(self, T):
        return self.zcb(0.0, np.asarray(T, dtype=float), self.r0)

    def simulate(self, times, n_paths: int = 2000, seed=None, antithetic: bool = True):
        t = _times(times)
        k, s, th = self.kappa, self.sigma, self.theta
        rng = _rng(seed)
        r = np.empty((n_paths, len(t)))
        if t[0] > 0:
            e0 = np.exp(-k * t[0])
            sd0 = s * np.sqrt((1 - e0**2) / (2 * k))
            r[:, 0] = (
                th
                + (self.r0 - th) * e0
                + sd0 * _normals(rng, n_paths, 1, antithetic)[:, 0]
            )
        else:
            r[:, 0] = self.r0
        z = _normals(rng, n_paths, len(t) - 1, antithetic)
        for i, dt in enumerate(np.diff(t)):
            e = np.exp(-k * dt)
            r[:, i + 1] = (
                th + (r[:, i] - th) * e + s * np.sqrt((1 - e**2) / (2 * k)) * z[:, i]
            )
        return r


def discount_factors(rates, times) -> np.ndarray:
    """Path-wise ``D(t0, t) = exp(-int r)`` by the trapezoid rule."""
    t = _times(times)
    r = _paths(rates, len(t), "rates")
    inc = 0.5 * (r[:, 1:] + r[:, :-1]) * np.diff(t)[None, :]
    return np.exp(
        -np.concatenate([np.zeros((len(r), 1)), np.cumsum(inc, axis=1)], axis=1)
    )


# ---------------------------------------------------------------------------
# swaps
# ---------------------------------------------------------------------------


def swap_schedule(maturity: float, freq: float = 0.5, start: float = 0.0) -> np.ndarray:
    """Reset/payment dates ``[start, start + freq, ..., maturity]``."""
    if maturity <= start or freq <= 0:
        raise ValueError("need maturity > start and freq > 0")
    n = int(np.ceil((maturity - start) / freq - 1e-9))
    d = start + freq * np.arange(n + 1)
    d[-1] = maturity
    return d


def simulation_grid(
    dates, steps_per_period: int = 4, include_zero: bool = True
) -> np.ndarray:
    """A grid that subdivides each interval of ``dates`` (keeps every date)."""
    d = np.unique(np.asarray(dates, dtype=float))
    if include_zero and d[0] > 0:
        d = np.concatenate([[0.0], d])
    pieces = [
        np.linspace(a, b, steps_per_period + 1)[:-1] for a, b in zip(d[:-1], d[1:])
    ]
    return np.concatenate(pieces + [d[-1:]])


def par_swap_rate(model, schedule) -> float:
    """Par fixed rate implied by the model's time-0 curve."""
    s = np.asarray(schedule, dtype=float)
    P = model.zcb0(s)
    acc = np.diff(s)
    return float((P[0] - P[-1]) / np.sum(acc * P[1:]))


def swap_values(
    model,
    rates,
    times,
    schedule,
    fixed_rate: float | None = None,
    notional: float = 1.0,
    payer: bool = True,
) -> np.ndarray:
    """Path-wise MtM of a vanilla swap (fixed vs floating, same schedule).

    ``schedule`` holds the first reset date followed by the payment dates
    (see :func:`swap_schedule`); every reset date must be on ``times`` so the
    floating coupon can be fixed on each path.  Coupons paid at ``t`` are
    excluded from the value at ``t``.  ``payer=True`` pays fixed.
    ``fixed_rate=None`` uses the par rate (time-0 value zero for a spot start).
    """
    t = _times(times)
    r = _paths(rates, len(t), "rates")
    s = np.asarray(schedule, dtype=float)
    if len(s) < 2 or np.any(np.diff(s) <= 0):
        raise ValueError("schedule must hold at least a start and one payment date")
    K = par_swap_rate(model, s) if fixed_rate is None else float(fixed_rate)
    acc = np.diff(s)
    reset_idx = []
    for d in s[:-1]:
        hit = np.where(np.isclose(t, d, atol=1e-9))[0]
        if d >= t[0] - 1e-12 and not len(hit):
            raise ValueError(f"reset date {d:g} is not on the simulation grid")
        reset_idx.append(hit[0] if len(hit) else None)
    out = np.zeros_like(r)
    for k, tk in enumerate(t):
        if tk >= s[-1] - 1e-12:
            continue
        rk = r[:, k]
        if tk < s[0] - 1e-12:
            fl = model.zcb(tk, s[0], rk) - model.zcb(tk, s[-1], rk)
            j = 1
        else:
            j = int(np.searchsorted(s, tk + 1e-12, side="right"))  # next payment index
            ri = reset_idx[j - 1]
            if ri is None:
                raise ValueError(
                    "cannot value a seasoned swap whose reset precedes the grid"
                )
            fix = 1.0 / model.zcb(s[j - 1], s[j], r[:, ri])
            fl = fix * model.zcb(tk, s[j], rk) - model.zcb(tk, s[-1], rk)
        fx = np.zeros(len(rk))
        for i in range(j, len(s)):
            fx += acc[i - 1] * model.zcb(tk, s[i], rk)
        v = fl - K * fx
        out[:, k] = notional * (v if payer else -v)
    return out


# ---------------------------------------------------------------------------
# FX forward
# ---------------------------------------------------------------------------


def simulate_fx_forward(
    spot: float,
    strike: float,
    maturity: float,
    times,
    sigma: float = 0.1,
    rd: float = 0.03,
    rf: float = 0.01,
    notional: float = 1.0,
    long: bool = True,
    n_paths: int = 5000,
    seed=None,
    antithetic: bool = True,
):
    """GBM spot paths and MtM of an FX forward (buy ``notional`` foreign at ``strike``).

    Returns ``(values, spot_paths)``.  Value at ``t < T`` is
    ``N (S_t e^{-rf (T-t)} - K e^{-rd (T-t)})``; zero after maturity.
    """
    t = _times(times)
    z = _normals(_rng(seed), n_paths, len(t), antithetic)
    dt = np.diff(np.concatenate([[0.0], t]))
    w = np.cumsum(np.sqrt(dt)[None, :] * z, axis=1)
    S = spot * np.exp((rd - rf - 0.5 * sigma**2) * t[None, :] + sigma * w)
    tau = np.clip(maturity - t, 0, None)
    v = notional * (S * np.exp(-rf * tau) - strike * np.exp(-rd * tau))
    v[:, t > maturity + 1e-12] = 0.0
    return (v if long else -v), S


def fx_forward_exposure(
    spot,
    strike,
    maturity,
    times,
    sigma=0.1,
    rd=0.03,
    rf=0.01,
    notional=1.0,
    long=True,
    q=0.95,
) -> pd.DataFrame:
    """Closed-form undiscounted EE and PFE_q of an uncollateralised FX forward."""
    t = _times(times)
    tau = np.clip(maturity - t, 0, None)
    a = notional * np.exp(-rf * tau)
    b = notional * strike * np.exp(-rd * tau)
    F = spot * np.exp((rd - rf) * t)
    sd = sigma * np.sqrt(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        if long:
            d1 = (np.log(a * F / b) + 0.5 * sd**2) / sd
            ee = a * F * stats.norm.cdf(d1) - b * stats.norm.cdf(d1 - sd)
            pfe = a * F * np.exp(sd * stats.norm.ppf(q) - 0.5 * sd**2) - b
        else:
            d1 = (np.log(b / (a * F)) + 0.5 * sd**2) / sd
            ee = b * stats.norm.cdf(d1) - a * F * stats.norm.cdf(d1 - sd)
            pfe = b - a * F * np.exp(sd * stats.norm.ppf(1 - q) - 0.5 * sd**2)
    v0 = (a * F - b) if long else (b - a * F)
    ee = np.where(sd > 0, ee, np.maximum(v0, 0))
    pfe = np.maximum(np.where(sd > 0, pfe, v0), 0)
    after = t > maturity + 1e-12
    ee[after] = 0.0
    pfe[after] = 0.0
    return pd.DataFrame({"t": t, "ee": ee, f"pfe_{q:g}": pfe})


# ---------------------------------------------------------------------------
# collateral and exposure
# ---------------------------------------------------------------------------


@dataclass
class CSA:
    """Collateral agreement terms (amounts in value units, ``mpor`` in years).

    ``threshold``: counterparty's unsecured threshold ``H``; ``own_threshold``:
    ours (two-way only, defaults to ``threshold``); ``mta``: minimum transfer
    amount; ``independent_amount``: initial margin held by us (posted by the
    counterparty, constant); ``mpor``: margin period of risk; ``two_way``:
    whether we post too.
    """

    threshold: float = 0.0
    mta: float = 0.0
    mpor: float = 10 / 250
    independent_amount: float = 0.0
    two_way: bool = True
    own_threshold: float | None = None

    def __post_init__(self):
        if self.threshold < 0 or self.mta < 0 or self.mpor < 0:
            raise ValueError("threshold, mta and mpor must be non-negative")
        if self.own_threshold is not None and self.own_threshold < 0:
            raise ValueError("own_threshold must be non-negative")


def collateral_balance(values, times, csa: CSA) -> np.ndarray:
    """Path-wise collateral balance *posted* at each date (before the MPoR lag)."""
    t = _times(times)
    v = _paths(values, len(t))
    own_h = csa.threshold if csa.own_threshold is None else csa.own_threshold
    target = np.maximum(v - csa.threshold, 0.0)
    if csa.two_way:
        target = target - np.maximum(-v - own_h, 0.0)
    bal = np.zeros_like(v)
    prev = np.zeros(len(v))
    for k in range(len(t)):
        move = target[:, k] - prev
        prev = (
            np.where(np.abs(move) >= csa.mta, target[:, k], prev)
            if csa.mta > 0
            else target[:, k]
        )
        bal[:, k] = prev
    return bal + csa.independent_amount


def _available_collateral(values, t, csa):
    bal = collateral_balance(values, t, csa)
    look = np.searchsorted(t, t - csa.mpor + 1e-12, side="right") - 1
    return bal[:, np.clip(look, 0, None)]


def exposure_paths(values, times, csa: CSA | None = None):
    """Path-wise ``(exposure, negative_exposure, collateral_held)`` of one netting set."""
    t = _times(times)
    v = _paths(values, len(t))
    c = np.zeros_like(v) if csa is None else _available_collateral(v, t, csa)
    return np.maximum(v - c, 0.0), np.maximum(c - v, 0.0), c


@dataclass
class ExposureProfile:
    """Exposure statistics by date (undiscounted, across paths)."""

    times: np.ndarray
    ee: np.ndarray
    ene: np.ndarray
    pfe: pd.DataFrame
    effective_ee: np.ndarray
    epe: float
    eepe: float
    epe_full: float
    n_paths: int
    ee_se: np.ndarray = field(repr=False, default=None)

    @property
    def ead(self) -> float:
        """IMM exposure at default ``alpha * EEPE`` with ``alpha = 1.4``."""
        return 1.4 * self.eepe

    @property
    def peak(self) -> dict:
        i = int(np.argmax(self.ee))
        q = self.pfe.columns[-1]
        j = int(np.argmax(self.pfe[q].to_numpy()))
        return {
            "peak_ee": float(self.ee[i]),
            "peak_ee_t": float(self.times[i]),
            f"peak_{q}": float(self.pfe[q].iloc[j]),
            f"peak_{q}_t": float(self.times[j]),
        }

    @property
    def table(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "t": self.times,
                "ee": self.ee,
                "ee_se": self.ee_se,
                "ene": self.ene,
                "effective_ee": self.effective_ee,
            }
        )
        return pd.concat([df, self.pfe.reset_index(drop=True)], axis=1)

    @property
    def summary(self) -> dict:
        return {
            "epe": self.epe,
            "eepe": self.eepe,
            "ead": self.ead,
            "epe_full": self.epe_full,
            "n_paths": self.n_paths,
            **self.peak,
        }


def _profile(E, NE, t, pfe_q) -> ExposureProfile:
    qs = tuple(np.atleast_1d(pfe_q).astype(float))
    if any(not 0 < q < 1 for q in qs):
        raise ValueError("pfe quantiles must be in (0, 1)")
    ee = E.mean(axis=0)
    ene = NE.mean(axis=0)
    pfe = pd.DataFrame({f"pfe_{q:g}": np.quantile(E, q, axis=0) for q in qs})
    eff = np.maximum.accumulate(ee)
    horizon = min(1.0, t[-1] - t[0])
    return ExposureProfile(
        times=t,
        ee=ee,
        ene=ene,
        pfe=pfe,
        effective_ee=eff,
        epe=_time_average(ee, t, horizon),
        eepe=_time_average(eff, t, horizon),
        epe_full=_time_average(ee, t),
        n_paths=len(E),
        ee_se=(
            E.std(axis=0, ddof=1) / np.sqrt(len(E)) if len(E) > 1 else np.zeros(len(t))
        ),
    )


def exposure_profile(
    values, times, csa: CSA | None = None, pfe_q=(0.95, 0.99)
) -> ExposureProfile:
    """EE, ENE, PFE, effective EE, EPE/EEPE of one netting set's MtM paths."""
    t = _times(times)
    E, NE, _ = exposure_paths(values, t, csa)
    return _profile(E, NE, t, pfe_q)


# ---------------------------------------------------------------------------
# CVA / DVA
# ---------------------------------------------------------------------------


def hazard_from_spread(spread: float, recovery: float = 0.4) -> float:
    """Flat hazard rate from a CDS spread (credit triangle ``s / (1 - R)``)."""
    if not 0 <= recovery < 1:
        raise ValueError("recovery must be in [0, 1)")
    if spread < 0:
        raise ValueError("spread must be non-negative")
    return spread / (1 - recovery)


def _discount(t, n_paths, rate, discount):
    if discount is None:
        return np.broadcast_to(np.exp(-rate * (t - t[0]))[None, :], (n_paths, len(t)))
    d = np.asarray(discount, dtype=float)
    if d.ndim == 1:
        if len(d) != len(t):
            raise ValueError("discount must match times")
        return np.broadcast_to(d[None, :], (n_paths, len(t)))
    return _paths(d, len(t), "discount")


def _calibrate_wwr(z, t, lam, b):
    """Path-wise survival with hazard exp(a_i + b z) matching exp(-lam t) on average."""
    n = len(z)
    S = np.ones((n, len(t)))
    a = np.full(len(t) - 1, np.log(lam) if lam > 0 else -np.inf)
    if lam == 0:
        return S, a
    Q = np.exp(-lam * (t - t[0]))
    for i, dt in enumerate(np.diff(t)):
        zi = z[:, i + 1]
        prev = S[:, i]

        def f(ai):
            return (
                np.mean(prev * np.exp(-np.exp(np.clip(ai + b * zi, -700, 50)) * dt))
                - Q[i + 1]
            )

        lo, hi = np.log(lam) - 40, np.log(lam) + 40
        if b == 0 or f(lo) * f(hi) > 0:
            ai = np.log(lam) if b == 0 else (lo if f(lo) < 0 else hi)
        else:
            ai = optimize.brentq(f, lo, hi, xtol=1e-12)
        a[i] = ai
        S[:, i + 1] = prev * np.exp(-np.exp(np.clip(ai + b * zi, -700, 50)) * dt)
    return S, a


@dataclass
class CVAResult:
    """CVA (or DVA) with its bucket breakdown and path-wise default weights."""

    value: float
    buckets: pd.DataFrame
    lgd: float
    hazard: float
    wwr: float
    weights: np.ndarray = field(repr=False)
    std_error: float = float("nan")

    def contribution(self, exposure) -> float:
        """CVA attributable to a path-wise exposure (same weights)."""
        E = np.asarray(exposure, dtype=float)
        ebar = 0.5 * (E[:, 1:] + E[:, :-1])
        return float(self.lgd * np.sum(np.mean(self.weights * ebar, axis=0)))


def _xva(E, t, spread, recovery, rate, discount, wwr, driver, other_survival=None):
    lam = hazard_from_spread(spread, recovery)
    n = len(E)
    D = _discount(t, n, rate, discount)
    if wwr != 0.0:
        if driver is None:
            raise ValueError(
                "wrong-way risk needs a driver (the counterparty value paths)"
            )
        drv = _paths(driver, len(t), "driver")
        sd = drv[:, 1:].std()
        z = (drv - drv[:, 1:].mean()) / sd if sd > 0 else np.zeros_like(drv)
    else:
        z = np.zeros_like(E)
    S, a = _calibrate_wwr(z, t, lam, float(wwr))
    pd_path = S[:, :-1] - S[:, 1:]
    w = D[:, 1:] * pd_path
    if other_survival is not None:
        w = w * other_survival[None, 1:]
    lgd = 1 - recovery
    ebar = 0.5 * (E[:, 1:] + E[:, :-1])
    per_path = lgd * np.sum(w * ebar, axis=1)
    contrib = lgd * np.mean(w * ebar, axis=0)
    buckets = pd.DataFrame(
        {
            "t_start": t[:-1],
            "t_end": t[1:],
            "survival": S.mean(axis=0)[1:],
            "pd": pd_path.mean(axis=0),
            "dee": np.mean(D[:, 1:] * E[:, 1:], axis=0),
            "contribution": contrib,
            "hazard_shift": a - (np.log(lam) if lam > 0 else 0.0),
        }
    )
    return CVAResult(
        value=float(contrib.sum()),
        buckets=buckets,
        lgd=lgd,
        hazard=lam,
        wwr=float(wwr),
        weights=w,
        std_error=float(per_path.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
    )


def cva(
    exposure,
    times,
    spread: float,
    recovery: float = 0.4,
    rate: float = 0.0,
    discount=None,
    wwr: float = 0.0,
    driver=None,
) -> CVAResult:
    """Unilateral CVA of path-wise exposure (see the module docstring).

    ``discount`` may be a 1-D curve on ``times`` or path-wise ``(n_paths,
    n_times)`` factors (e.g. :func:`discount_factors`); else ``exp(-rate t)``.
    ``wwr`` is the Hull-White wrong-way coefficient on the standardised
    ``driver`` paths (defaults to none).
    """
    t = _times(times)
    E = _paths(exposure, len(t), "exposure")
    if np.any(E < 0):
        raise ValueError("exposure must be non-negative (use exposure_paths)")
    return _xva(E, t, spread, recovery, rate, discount, wwr, driver)


def dva(
    negative_exposure,
    times,
    own_spread: float,
    own_recovery: float = 0.4,
    rate: float = 0.0,
    discount=None,
    counterparty_spread: float | None = None,
    counterparty_recovery: float = 0.4,
) -> CVAResult:
    """DVA from expected negative exposure and our own spread.

    With ``counterparty_spread`` set, each bucket is weighted by the
    counterparty's survival (first-to-default, independent defaults).
    """
    t = _times(times)
    NE = _paths(negative_exposure, len(t), "negative_exposure")
    if np.any(NE < 0):
        raise ValueError("negative exposure must be non-negative")
    other = None
    if counterparty_spread is not None:
        lam_c = hazard_from_spread(counterparty_spread, counterparty_recovery)
        other = np.exp(-lam_c * (t - t[0]))
    return _xva(NE, t, own_spread, own_recovery, rate, discount, 0.0, None, other)


# ---------------------------------------------------------------------------
# book of trades with netting sets
# ---------------------------------------------------------------------------


class CounterpartyBook:
    """Trades facing one counterparty, grouped into netting sets with CSAs."""

    def __init__(self, times, rate: float = 0.0, discount=None):
        self.times = _times(times)
        self.rate = rate
        self.discount = discount
        self.trades: dict[str, np.ndarray] = {}
        self.netting: dict[str, str] = {}
        self.csas: dict[str, CSA] = {}
        self._n = None

    def add_trade(self, name: str, values, netting_set: str | None = None):
        """Add MtM paths; ``netting_set=None`` puts the trade in its own set."""
        v = _paths(values, len(self.times), f"values of {name}")
        if self._n is not None and len(v) != self._n:
            raise ValueError("all trades must share the same number of paths")
        if name in self.trades:
            raise ValueError(f"duplicate trade name {name!r}")
        self._n = len(v)
        self.trades[name] = v
        self.netting[name] = name if netting_set is None else str(netting_set)
        return self

    def set_csa(self, netting_set: str, csa: CSA | None):
        if netting_set not in self.netting_sets:
            raise KeyError(f"unknown netting set {netting_set!r}")
        if csa is None:
            self.csas.pop(netting_set, None)
        else:
            self.csas[netting_set] = csa
        return self

    @property
    def netting_sets(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for tr, ns in self.netting.items():
            out.setdefault(ns, []).append(tr)
        return out

    def _require(self):
        if not self.trades:
            raise ValueError("the book has no trades")

    def set_values(self, exclude=()) -> dict[str, np.ndarray]:
        self._require()
        out = {}
        for ns, trs in self.netting_sets.items():
            keep = [tr for tr in trs if tr not in exclude]
            if keep:
                out[ns] = np.sum([self.trades[tr] for tr in keep], axis=0)
        return out

    def exposure_paths(self, exclude=()):
        """Counterparty-level ``(E, NE)``: sum over netting sets."""
        E = np.zeros((self._n or 0, len(self.times)))
        NE = np.zeros_like(E)
        for ns, v in self.set_values(exclude).items():
            e, ne, _ = exposure_paths(v, self.times, self.csas.get(ns))
            E += e
            NE += ne
        return E, NE

    def profile(
        self, pfe_q=(0.95, 0.99), netting_set: str | None = None
    ) -> ExposureProfile:
        if netting_set is None:
            E, NE = self.exposure_paths()
            return _profile(E, NE, self.times, pfe_q)
        return exposure_profile(
            self.set_values()[netting_set],
            self.times,
            self.csas.get(netting_set),
            pfe_q,
        )

    def _driver(self, exclude=()):
        return np.sum(list(self.set_values(exclude).values()), axis=0)

    def cva(self, spread, recovery=0.4, wwr: float = 0.0, exclude=()) -> CVAResult:
        E, _ = self.exposure_paths(exclude)
        drv = self._driver(exclude) if wwr else None
        return cva(E, self.times, spread, recovery, self.rate, self.discount, wwr, drv)

    def dva(
        self,
        own_spread,
        own_recovery=0.4,
        counterparty_spread=None,
        counterparty_recovery=0.4,
    ) -> CVAResult:
        _, NE = self.exposure_paths()
        return dva(
            NE,
            self.times,
            own_spread,
            own_recovery,
            self.rate,
            self.discount,
            counterparty_spread,
            counterparty_recovery,
        )

    def trade_exposures(self) -> dict[str, np.ndarray]:
        """Path-wise exposure allocated to each trade (sums to the book exposure)."""
        out = {}
        for ns, trs in self.netting_sets.items():
            V = np.sum([self.trades[tr] for tr in trs], axis=0)
            E, _, _ = exposure_paths(V, self.times, self.csas.get(ns))
            small = np.abs(V) < 1e-12
            safe = np.where(small, 1.0, V)
            for tr in trs:
                share = np.where(small, 1.0 / len(trs), self.trades[tr] / safe)
                out[tr] = E * share
        return out

    def ee_contributions(self) -> pd.DataFrame:
        """EE contribution of each trade by date (columns add up to book EE)."""
        alloc = self.trade_exposures()
        return pd.DataFrame(
            {tr: e.mean(axis=0) for tr, e in alloc.items()},
            index=pd.Index(self.times, name="t"),
        )

    def allocate(self, spread, recovery=0.4, wwr: float = 0.0) -> pd.DataFrame:
        """Per-trade standalone, allocated (Euler) and incremental CVA and EPE."""
        total = self.cva(spread, recovery, wwr)
        alloc = self.trade_exposures()
        rows = []
        for tr, e in alloc.items():
            v = self.trades[tr]
            e_alone, _, _ = exposure_paths(
                v, self.times, self.csas.get(self.netting[tr])
            )
            alone = cva(
                e_alone,
                self.times,
                spread,
                recovery,
                self.rate,
                self.discount,
                wwr,
                v if wwr else None,
            )
            without = (
                self.cva(spread, recovery, wwr, exclude=(tr,)).value
                if len(self.trades) > 1
                else 0.0
            )
            rows.append(
                {
                    "trade": tr,
                    "netting_set": self.netting[tr],
                    "epe_standalone": _time_average(e_alone.mean(axis=0), self.times),
                    "epe_allocated": _time_average(e.mean(axis=0), self.times),
                    "cva_standalone": alone.value,
                    "cva_allocated": total.contribution(e),
                    "cva_incremental": total.value - without,
                }
            )
        df = pd.DataFrame(rows).set_index("trade")
        df["share_of_cva"] = (
            df["cva_allocated"] / total.value if total.value else np.nan
        )
        return df

    def netting_benefit(self, spread, recovery=0.4) -> dict:
        """CVA with no netting (every trade alone, no CSA) vs the book as set up."""
        gross = sum(
            cva(
                np.maximum(v, 0), self.times, spread, recovery, self.rate, self.discount
            ).value
            for v in self.trades.values()
        )
        net = self.cva(spread, recovery).value
        return {
            "cva_gross": gross,
            "cva_net": net,
            "benefit": gross - net,
            "benefit_pct": (gross - net) / gross if gross else np.nan,
        }


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def exposure_profile_plot(profile: ExposureProfile, ax=None, title=None, show_ene=True):
    """EE with standard-error band, PFE lines, effective EE and EEPE."""
    fig, ax = _get_ax(ax)
    t = profile.times
    ax.plot(t, profile.ee, color="C0", lw=2, label="EE")
    if profile.ee_se is not None:
        ax.fill_between(
            t,
            profile.ee - 2 * profile.ee_se,
            profile.ee + 2 * profile.ee_se,
            color="C0",
            alpha=0.2,
            lw=0,
        )
    for i, col in enumerate(profile.pfe.columns):
        ax.plot(
            t,
            profile.pfe[col],
            color="C3",
            lw=1.3,
            ls=["--", ":", "-."][i % 3],
            label=col.upper().replace("_", " "),
        )
    ax.plot(t, profile.effective_ee, color="C2", lw=1, ls="--", label="effective EE")
    ax.axhline(
        profile.eepe, color="C2", lw=0.8, ls=":", label=f"EEPE {profile.eepe:.4g}"
    )
    if show_ene:
        ax.plot(t, -profile.ene, color="C7", lw=1.2, label="-ENE")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("time (years)")
    ax.set_ylabel("exposure")
    ax.set_title(title or "Exposure profile")
    ax.legend(fontsize=8)
    return fig, ax


def exposure_paths_plot(values, times, n_show: int = 50, ax=None, title=None, seed=0):
    """A sample of MtM paths with 5/50/95% quantiles."""
    fig, ax = _get_ax(ax)
    t = _times(times)
    v = _paths(values, len(t))
    idx = np.random.default_rng(seed).choice(len(v), min(n_show, len(v)), replace=False)
    ax.plot(t, v[idx].T, color="grey", lw=0.5, alpha=0.4)
    for q, ls in ((0.05, ":"), (0.5, "-"), (0.95, ":")):
        ax.plot(
            t, np.quantile(v, q, axis=0), color="C0", lw=1.5, ls=ls, label=f"q{q:g}"
        )
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("time (years)")
    ax.set_ylabel("MtM")
    ax.set_title(title or "Simulated MtM paths")
    ax.legend(fontsize=8)
    return fig, ax


def collateral_plot(values, times, csa: CSA, path: int = 0, ax=None, title=None):
    """One path: MtM, collateral held (after MPoR lag) and residual exposure."""
    fig, ax = _get_ax(ax)
    t = _times(times)
    v = _paths(values, len(t))
    E, _, C = exposure_paths(v, t, csa)
    ax.plot(t, v[path], color="C0", lw=1.4, label="MtM")
    ax.step(t, C[path], where="post", color="C1", lw=1.2, label="collateral held")
    ax.fill_between(t, 0, E[path], color="C3", alpha=0.3, step=None, label="exposure")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("time (years)")
    ax.set_ylabel("value")
    ax.set_title(
        title
        or f"Collateral (H={csa.threshold:g}, MTA={csa.mta:g}, "
        f"MPoR={csa.mpor * 250:.0f}d), path {path}"
    )
    ax.legend(fontsize=8)
    return fig, ax


def cva_buckets_plot(result: CVAResult, ax=None, title=None):
    """CVA by time bucket (bars) with cumulative CVA (line)."""
    fig, ax = _get_ax(ax)
    b = result.buckets
    width = (b["t_end"] - b["t_start"]).to_numpy()
    ax.bar(
        b["t_start"],
        b["contribution"],
        width=width,
        align="edge",
        color="C0",
        alpha=0.7,
        label="bucket CVA",
    )
    ax2 = ax.twinx()
    ax2.plot(
        b["t_end"], b["contribution"].cumsum(), color="C3", lw=1.5, label="cumulative"
    )
    ax2.set_ylabel("cumulative", color="C3")
    ax.set_xlabel("time (years)")
    ax.set_ylabel("CVA per bucket")
    tag = f", WWR b={result.wwr:g}" if result.wwr else ""
    ax.set_title(title or f"CVA {result.value:.4g} (s.e. {result.std_error:.2g}){tag}")
    return fig, ax


def contribution_plot(book: CounterpartyBook, ax=None, title=None):
    """Stacked EE contributions by trade (negatives are offsets from netting)."""
    fig, ax = _get_ax(ax)
    df = book.ee_contributions()
    t = df.index.to_numpy()
    pos = np.zeros(len(t))
    neg = np.zeros(len(t))
    for i, c in enumerate(df.columns):
        y = df[c].to_numpy()
        up = np.where(y > 0, y, 0)
        dn = np.where(y < 0, y, 0)
        ax.fill_between(t, pos, pos + up, color=f"C{i % 10}", alpha=0.6, label=c, lw=0)
        ax.fill_between(t, neg, neg + dn, color=f"C{i % 10}", alpha=0.6, lw=0)
        pos += up
        neg += dn
    ax.plot(t, df.sum(axis=1), color="black", lw=1.5, label="book EE")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("time (years)")
    ax.set_ylabel("EE contribution")
    ax.set_title(title or "EE allocated to trades")
    ax.legend(fontsize=8, ncol=2)
    return fig, ax


def counterparty_dashboard(
    book: CounterpartyBook,
    spread: float,
    recovery: float = 0.4,
    wwr: float = 0.0,
    figsize=(14, 9),
):
    """Profile, CVA buckets, trade contributions and CVA allocation."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    prof = book.profile()
    res = book.cva(spread, recovery, wwr)
    exposure_profile_plot(prof, ax=axes[0, 0])
    cva_buckets_plot(res, ax=axes[0, 1])
    contribution_plot(book, ax=axes[1, 0])
    alloc = book.allocate(spread, recovery, wwr)
    x = np.arange(len(alloc))
    w = 0.27
    ax = axes[1, 1]
    ax.bar(x - w, alloc["cva_standalone"], w, label="standalone")
    ax.bar(x, alloc["cva_allocated"], w, label="allocated")
    ax.bar(x + w, alloc["cva_incremental"], w, label="incremental")
    ax.set_xticks(x)
    ax.set_xticklabels(alloc.index, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("CVA")
    ax.set_title("CVA by trade")
    ax.legend(fontsize=8)
    fig.suptitle(
        f"Counterparty: {len(book.trades)} trades in {len(book.netting_sets)} netting sets, "
        f"EEPE {prof.eepe:.4g}, CVA {res.value:.4g} (spread {spread * 1e4:.0f}bp)"
    )
    fig.tight_layout()
    return fig, axes
