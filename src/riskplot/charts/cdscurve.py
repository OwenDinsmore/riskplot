"""Credit default swap curves: hazard bootstrapping, survival and spread risk.

Single-name CDS analytics on a piecewise-constant hazard rate curve, priced
exactly (no numerical quadrature) under a piecewise-flat-forward discount
curve:

* :func:`bootstrap_hazard` strips a hazard curve from par spreads or from
  standard-coupon points-upfront quotes, tenor by tenor, and flags quotes that
  would need a negative forward hazard (inverted spreads too steep to be
  arbitrage-free under the recovery assumption).
* :class:`HazardCurve` gives survival, cumulative/forward default
  probabilities and par spreads; :func:`default_probabilities` tabulates them
  next to the credit-triangle approximation ``s / (1 - R)``.
* :class:`CDSTrade` values a contract (protection leg, risky annuity / RPV01,
  premium leg with accrual on default, MtM to buyer or seller).
* :func:`cds_risk` reports parallel and bucketed CS01 (re-bootstrapped spread
  bumps), spread convexity, Rec01, IR01 and jump-to-default; and
  :func:`spread_scenarios` compares full revaluation under parallel spread
  shifts with the CS01 (and CS01 + convexity) approximations.
* :func:`upfront_to_spread` / :func:`spread_to_upfront` convert quotes using a
  flat hazard curve (the "conventional spread" convention).

Plots: :func:`hazard_curve_plot`, :func:`default_probability_plot`,
:func:`cs01_ladder_plot`, :func:`spread_scenario_plot` and
:func:`cds_dashboard`.

Conventions: times are year fractions from today, rates are continuously
compounded, spreads and coupons are in basis points, upfronts are fractions of
notional paid by the protection buyer (``0.03`` = 3 points).  Premium accruals
use ``accrual_factor`` (default ``365/360`` for ACT/360 on a 365-day year).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

__all__ = [
    "DiscountCurve",
    "HazardCurve",
    "CDSTrade",
    "cds_legs",
    "bootstrap_hazard",
    "default_probabilities",
    "upfront_to_spread",
    "spread_to_upfront",
    "cds_risk",
    "spread_scenarios",
    "hazard_curve_plot",
    "default_probability_plot",
    "cs01_ladder_plot",
    "spread_scenario_plot",
    "cds_dashboard",
]

BP = 1e-4
ACT360 = 365.0 / 360.0


# ---------------------------------------------------------------------------
# Piecewise-constant curves
# ---------------------------------------------------------------------------


def _as_knots(knots, values, name: str) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(knots, dtype=float).ravel()
    v = np.asarray(values, dtype=float).ravel()
    if t.size == 0 or t.size != v.size:
        raise ValueError(f"{name}: knots and values must be non-empty, same length")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name}: knots and values must be finite")
    if t[0] <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError(f"{name}: knots must be positive and strictly increasing")
    return t, v


class _PiecewiseFlat:
    """``f(s) = values[i]`` on ``(knots[i-1], knots[i]]``; flat beyond the end."""

    def __init__(self, knots, values, name: str):
        self.knots, self.values = _as_knots(knots, values, name)
        widths = np.diff(np.concatenate([[0.0], self.knots]))
        self._cum = np.concatenate([[0.0], np.cumsum(widths * self.values)])

    def value(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        idx = np.searchsorted(self.knots, t, side="left")
        return self.values[np.minimum(idx, self.values.size - 1)]

    def integral(self, t) -> np.ndarray:
        """``int_0^t f(s) ds`` (exact)."""
        t = np.asarray(t, dtype=float)
        if np.any(t < 0):
            raise ValueError("times must be non-negative")
        idx = np.minimum(np.searchsorted(self.knots, t, side="left"), self.knots.size)
        start = np.where(idx > 0, self.knots[np.maximum(idx - 1, 0)], 0.0)
        rate = self.values[np.minimum(idx, self.values.size - 1)]
        return self._cum[idx] + (t - start) * rate


class DiscountCurve(_PiecewiseFlat):
    """Discount curve with piecewise-flat continuously compounded forwards.

    Parameters
    ----------
    rates : float or sequence
        A flat continuously compounded rate, or zero rates at ``tenors``.
    tenors : sequence, optional
        Zero-rate tenors (years).  Forwards are flat between tenors and the
        last forward is extrapolated.
    """

    def __init__(self, rates: float | Sequence[float] = 0.0, tenors=None):
        if tenors is None:
            r = float(np.asarray(rates, dtype=float).ravel()[0])
            if np.ndim(rates) and np.size(rates) != 1:
                raise ValueError("pass tenors with a sequence of zero rates")
            super().__init__([1.0], [r], "DiscountCurve")
            self.zero_tenors = np.array([1.0])
            self.zero_rates = np.array([r])
            return
        t, z = _as_knots(tenors, rates, "DiscountCurve")
        integ = t * z
        fwd = np.diff(np.concatenate([[0.0], integ])) / np.diff(
            np.concatenate([[0.0], t])
        )
        super().__init__(t, fwd, "DiscountCurve")
        self.zero_tenors, self.zero_rates = t, z

    def df(self, t) -> np.ndarray:
        return np.exp(-self.integral(t))

    def shifted(self, bump: float) -> DiscountCurve:
        """Parallel shift of the zero rates by ``bump`` (decimal)."""
        return DiscountCurve(self.zero_rates + bump, self.zero_tenors)


def _as_discount(discount) -> DiscountCurve:
    if isinstance(discount, DiscountCurve):
        return discount
    if discount is None:
        return DiscountCurve(0.0)
    if np.ndim(discount) == 0:
        return DiscountCurve(float(discount))
    raise TypeError("discount must be a DiscountCurve or a flat rate")


class HazardCurve(_PiecewiseFlat):
    """Piecewise-constant hazard rate curve with a recovery assumption.

    ``hazards[i]`` applies on ``(tenors[i-1], tenors[i]]``; beyond the last
    tenor the last hazard is extrapolated.  Bootstrapped curves also carry the
    input quotes and fit diagnostics in :attr:`quotes`.
    """

    def __init__(
        self,
        tenors,
        hazards,
        recovery: float = 0.4,
        discount: DiscountCurve | float | None = None,
        *,
        freq: int = 4,
        accrual_factor: float = ACT360,
        accrual_on_default: bool = True,
        quotes: pd.DataFrame | None = None,
    ):
        super().__init__(tenors, hazards, "HazardCurve")
        if not 0.0 <= recovery < 1.0:
            raise ValueError("recovery must be in [0, 1)")
        if freq < 1:
            raise ValueError("freq must be >= 1")
        self.tenors, self.hazards = self.knots, self.values
        self.recovery = float(recovery)
        self.discount = _as_discount(discount)
        self.freq = int(freq)
        self.accrual_factor = float(accrual_factor)
        self.accrual_on_default = bool(accrual_on_default)
        self.quotes = quotes

    # -- probabilities -----------------------------------------------------

    def survival(self, t) -> np.ndarray:
        return np.exp(-self.integral(t))

    def default_probability(self, t) -> np.ndarray:
        return 1.0 - self.survival(t)

    def forward_hazard(self, t) -> np.ndarray:
        return self.value(t)

    def conditional_default_probability(self, t0, t1) -> np.ndarray:
        """P(default in (t0, t1] | alive at t0)."""
        return 1.0 - self.survival(t1) / self.survival(t0)

    # -- pricing -----------------------------------------------------------

    def legs(self, maturity: float) -> tuple[float, float]:
        """(protection leg PV, RPV01) per unit notional; RPV01 per unit spread."""
        return cds_legs(self, maturity)

    def par_spread(self, maturity) -> np.ndarray | float:
        """Par spread in bp for one or several maturities."""
        mats = np.atleast_1d(np.asarray(maturity, dtype=float))
        out = np.empty(mats.size)
        for i, m in enumerate(mats):
            prot, rpv = cds_legs(self, m)
            out[i] = prot / rpv / BP
        return float(out[0]) if np.ndim(maturity) == 0 else out

    def replace(self, **kwargs) -> HazardCurve:
        params = dict(
            tenors=self.tenors,
            hazards=self.hazards,
            recovery=self.recovery,
            discount=self.discount,
            freq=self.freq,
            accrual_factor=self.accrual_factor,
            accrual_on_default=self.accrual_on_default,
            quotes=self.quotes,
        )
        params.update(kwargs)
        return HazardCurve(
            params.pop("tenors"),
            params.pop("hazards"),
            params.pop("recovery"),
            params.pop("discount"),
            **params,
        )


# ---------------------------------------------------------------------------
# Exact leg pricing
# ---------------------------------------------------------------------------


def _schedule(maturity: float, freq: int) -> np.ndarray:
    """Coupon dates rolled back from maturity; short first stub kept."""
    step = 1.0 / freq
    n = int(np.ceil(maturity * freq - 1e-9))
    dates = maturity - step * np.arange(n)[::-1]
    dates = dates[dates > 1e-12]
    return np.concatenate([[0.0], dates])


def _phi1(k: np.ndarray, h: np.ndarray) -> np.ndarray:
    """int_0^h e^{-k u} du."""
    small = np.abs(k * h) < 1e-8
    safe = np.where(small, 1.0, k)
    return np.where(small, h - k * h * h / 2.0, -np.expm1(-safe * h) / safe)


def _phi2(k: np.ndarray, h: np.ndarray) -> np.ndarray:
    """int_0^h u e^{-k u} du."""
    kh = k * h
    small = np.abs(kh) < 1e-5
    safe = np.where(small, 1.0, k)
    exact = (1.0 - np.exp(-safe * h) * (1.0 + safe * h)) / (safe * safe)
    series = h * h / 2.0 - k * h**3 / 3.0 + k * k * h**4 / 8.0
    return np.where(small, series, exact)


def cds_legs(curve: HazardCurve, maturity: float) -> tuple[float, float]:
    """Exact protection-leg PV and RPV01 per unit notional.

    The protection leg is ``(1-R) int_0^T lambda(s) S(s) D(s) ds``; the risky
    annuity sums ``accrual * S(t_i) D(t_i)`` over coupon dates plus, when
    ``accrual_on_default``, the accrued coupon paid at default.  Both are
    integrated in closed form on the merged grid of coupon dates, hazard knots
    and discount knots, where hazard and forward rate are constant.
    """
    maturity = float(maturity)
    if not np.isfinite(maturity) or maturity <= 0:
        raise ValueError("maturity must be positive")
    sched = _schedule(maturity, curve.freq)
    knots = np.concatenate([curve.knots, curve.discount.knots])
    knots = knots[(knots > 0) & (knots < maturity)]
    grid = np.unique(np.concatenate([sched, knots]))
    a, b = grid[:-1], grid[1:]
    h = b - a
    mid = 0.5 * (a + b)
    lam = curve.value(mid)
    fwd = curve.discount.value(mid)
    k = lam + fwd
    ea = curve.survival(a) * curve.discount.df(a)
    protection = (1.0 - curve.recovery) * float(np.sum(lam * ea * _phi1(k, h)))

    ends = sched[1:]
    eb = curve.survival(ends) * curve.discount.df(ends)
    alpha = np.diff(sched) * curve.accrual_factor
    rpv01 = float(np.sum(alpha * eb))
    if curve.accrual_on_default:
        period = np.searchsorted(sched, a, side="right") - 1
        c = a - sched[period]
        aod = lam * ea * (c * _phi1(k, h) + _phi2(k, h))
        rpv01 += curve.accrual_factor * float(np.sum(aod))
    return protection, rpv01


# ---------------------------------------------------------------------------
# Bootstrapping
# ---------------------------------------------------------------------------


def _check_tenors(tenors) -> np.ndarray:
    t = np.asarray(tenors, dtype=float).ravel()
    if t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("tenors must be non-empty and finite")
    if t[0] <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("tenors must be positive and strictly increasing")
    return t


def bootstrap_hazard(
    tenors,
    spreads_bp=None,
    *,
    upfronts=None,
    coupon_bp: float | Sequence[float] | None = None,
    recovery: float = 0.4,
    discount: DiscountCurve | float | None = 0.0,
    freq: int = 4,
    accrual_factor: float = ACT360,
    accrual_on_default: bool = True,
    hazard_floor: float = 0.0,
    max_hazard: float = 50.0,
) -> HazardCurve:
    """Strip a piecewise-constant hazard curve from CDS quotes.

    Pass either par spreads (``spreads_bp``) or points upfront (``upfronts``,
    fraction of notional paid by the buyer) with a running ``coupon_bp``
    (scalar or per tenor).  Each tenor's hazard is solved so that its quote
    reprices exactly given the earlier tenors.  If a quote needs a hazard
    below ``hazard_floor`` (default 0: survival may not rise) the hazard is
    floored, the residual pricing error recorded and the tenor flagged in
    ``curve.quotes['arbitrage']``.
    """
    t = _check_tenors(tenors)
    if (spreads_bp is None) == (upfronts is None):
        raise ValueError("pass exactly one of spreads_bp or upfronts")
    if upfronts is not None:
        if coupon_bp is None:
            raise ValueError("upfront quotes need coupon_bp")
        up = np.asarray(upfronts, dtype=float).ravel()
        cpn = np.broadcast_to(np.asarray(coupon_bp, dtype=float), t.shape) * BP
        if up.size != t.size:
            raise ValueError("upfronts must match tenors")
        if np.any(up >= 1.0 - recovery):
            raise ValueError("upfront must be below 1 - recovery")
    else:
        s = np.asarray(spreads_bp, dtype=float).ravel()
        if s.size != t.size:
            raise ValueError("spreads_bp must match tenors")
        if np.any(~np.isfinite(s)) or np.any(s <= 0):
            raise ValueError("spreads must be positive and finite")
        cpn = s * BP
        up = np.zeros_like(s)

    disc = _as_discount(discount)
    hazards = np.full(t.size, max(hazard_floor, 1e-12))
    flags = np.zeros(t.size, dtype=bool)
    errors = np.zeros(t.size)
    opts = dict(
        recovery=recovery,
        discount=disc,
        freq=freq,
        accrual_factor=accrual_factor,
        accrual_on_default=accrual_on_default,
    )

    for i in range(t.size):

        def objective(lam, i=i):
            hz = hazards.copy()
            hz[i:] = lam
            curve = HazardCurve(t, hz, **opts)
            prot, rpv = cds_legs(curve, t[i])
            return prot - cpn[i] * rpv - up[i]

        lo = hazard_floor
        f_lo = objective(lo)
        if f_lo >= 0:
            hazards[i:] = lo
            flags[i] = f_lo > 1e-12
            errors[i] = f_lo
            continue
        hi = max(2.0 * cpn[i] / (1.0 - recovery), 0.01)
        while objective(hi) < 0:
            hi *= 2.0
            if hi > max_hazard:
                raise ValueError(
                    f"tenor {t[i]:g}y: no hazard below {max_hazard} fits the quote"
                )
        hazards[i:] = brentq(objective, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=200)

    curve = HazardCurve(t, hazards, **opts)
    par = curve.par_spread(t)
    quotes = pd.DataFrame(
        {
            "tenor": t,
            "quote_spread_bp": spreads_bp if spreads_bp is not None else np.nan,
            "upfront": upfronts if upfronts is not None else np.nan,
            "coupon_bp": cpn / BP if upfronts is not None else np.nan,
            "hazard": hazards,
            "par_spread_bp": par,
            "survival": curve.survival(t),
            "pricing_error": errors,
            "arbitrage": flags,
        }
    )
    curve.quotes = quotes
    return curve


def _rebuild(curve: HazardCurve, par_bp=None, **kwargs) -> HazardCurve:
    """Re-bootstrap from the curve's par spreads (optionally replaced)."""
    par = curve.par_spread(curve.tenors) if par_bp is None else par_bp
    params = dict(
        recovery=curve.recovery,
        discount=curve.discount,
        freq=curve.freq,
        accrual_factor=curve.accrual_factor,
        accrual_on_default=curve.accrual_on_default,
        hazard_floor=min(0.0, float(curve.hazards.min())),
    )
    params.update(kwargs)
    return bootstrap_hazard(curve.tenors, par, **params)


def default_probabilities(curve: HazardCurve, horizons=None) -> pd.DataFrame:
    """Survival, cumulative/conditional PDs and forward hazards by horizon.

    ``triangle_hazard`` is the credit-triangle approximation ``s / (1 - R)``
    from the par spread to each horizon, for comparison with the average
    bootstrapped hazard ``-log S(t) / t``.
    """
    if horizons is None:
        horizons = np.arange(1, int(np.ceil(curve.tenors[-1])) + 1, dtype=float)
    h = _check_tenors(horizons)
    prev = np.concatenate([[0.0], h[:-1]])
    surv = curve.survival(h)
    par = curve.par_spread(h)
    return pd.DataFrame(
        {
            "horizon": h,
            "survival": surv,
            "cumulative_pd": 1.0 - surv,
            "conditional_pd": curve.conditional_default_probability(prev, h),
            "forward_hazard": curve.forward_hazard(h),
            "average_hazard": -np.log(surv) / h,
            "par_spread_bp": par,
            "triangle_hazard": par * BP / (1.0 - curve.recovery),
        }
    )


def _flat_curve(lam, recovery, discount, freq, accrual_factor, aod, maturity):
    return HazardCurve(
        [maturity],
        [lam],
        recovery,
        discount,
        freq=freq,
        accrual_factor=accrual_factor,
        accrual_on_default=aod,
    )


def upfront_to_spread(
    upfront: float,
    coupon_bp: float,
    maturity: float,
    *,
    recovery: float = 0.4,
    discount: DiscountCurve | float | None = 0.0,
    freq: int = 4,
    accrual_factor: float = ACT360,
    accrual_on_default: bool = True,
) -> float:
    """Conventional (flat-hazard) par spread in bp equivalent to an upfront."""
    curve = bootstrap_hazard(
        [maturity],
        upfronts=[upfront],
        coupon_bp=coupon_bp,
        recovery=recovery,
        discount=discount,
        freq=freq,
        accrual_factor=accrual_factor,
        accrual_on_default=accrual_on_default,
    )
    return float(curve.par_spread(maturity))


def spread_to_upfront(
    spread_bp: float,
    coupon_bp: float,
    maturity: float,
    *,
    recovery: float = 0.4,
    discount: DiscountCurve | float | None = 0.0,
    freq: int = 4,
    accrual_factor: float = ACT360,
    accrual_on_default: bool = True,
) -> float:
    """Upfront (fraction of notional, paid by buyer) for a flat par spread."""
    curve = bootstrap_hazard(
        [maturity],
        [spread_bp],
        recovery=recovery,
        discount=discount,
        freq=freq,
        accrual_factor=accrual_factor,
        accrual_on_default=accrual_on_default,
    )
    prot, rpv = cds_legs(curve, maturity)
    return prot - coupon_bp * BP * rpv


# ---------------------------------------------------------------------------
# Trades and risk
# ---------------------------------------------------------------------------


@dataclass
class CDSTrade:
    """A single-name CDS position.

    ``side='buy'`` is long protection (pays the coupon, gains when spreads
    widen); ``'sell'`` is short protection.
    """

    maturity: float
    coupon_bp: float
    notional: float = 10_000_000.0
    side: str = "buy"
    name: str = field(default="")

    def __post_init__(self):
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if not self.maturity > 0:
            raise ValueError("maturity must be positive")
        if not self.name:
            self.name = f"{self.side} {self.maturity:g}y @{self.coupon_bp:g}bp"

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "buy" else -1.0

    def value(self, curve: HazardCurve) -> float:
        """Mark-to-market (clean, no accrued) to the position holder."""
        prot, rpv = cds_legs(curve, self.maturity)
        return self.sign * self.notional * (prot - self.coupon_bp * BP * rpv)

    def details(self, curve: HazardCurve) -> dict:
        prot, rpv = cds_legs(curve, self.maturity)
        mtm = self.sign * self.notional * (prot - self.coupon_bp * BP * rpv)
        return {
            "trade": self.name,
            "side": self.side,
            "maturity": self.maturity,
            "notional": self.notional,
            "coupon_bp": self.coupon_bp,
            "par_spread_bp": prot / rpv / BP,
            "protection_leg": self.notional * prot,
            "premium_leg": self.notional * self.coupon_bp * BP * rpv,
            "rpv01": rpv,
            "upfront": prot - self.coupon_bp * BP * rpv,
            "mtm": mtm,
        }


def _as_trades(trades) -> list[CDSTrade]:
    if isinstance(trades, CDSTrade):
        return [trades]
    trades = list(trades)
    if not trades or not all(isinstance(x, CDSTrade) for x in trades):
        raise TypeError("trades must be a CDSTrade or a non-empty list of them")
    return trades


def _book_value(trades, curve) -> np.ndarray:
    return np.array([tr.value(curve) for tr in trades])


@dataclass
class CDSRiskReport:
    """Output of :func:`cds_risk`."""

    trades: pd.DataFrame
    bucketed_cs01: pd.DataFrame
    curve: HazardCurve
    bump_bp: float

    def summary(self) -> pd.Series:
        cols = ["mtm", "cs01", "cs01_down", "convexity", "rec01", "ir01", "jtd"]
        total = self.trades[cols].sum()
        total["bucketed_sum"] = float(self.bucketed_cs01["total"].sum())
        return total


def cds_risk(
    trades: CDSTrade | Sequence[CDSTrade],
    curve: HazardCurve,
    *,
    bump_bp: float = 1.0,
    recovery_bump: float = 0.01,
    rate_bump_bp: float = 1.0,
) -> CDSRiskReport:
    """Spread, recovery, rate and default risk of a book on one curve.

    Every sensitivity re-bootstraps the curve from bumped par spreads (or a
    bumped recovery / discount curve with spreads held), then fully revalues:

    * ``cs01``: value change for +``bump_bp`` on every par spread
      (``cs01_down`` for −``bump_bp``; ``convexity`` = up + down);
    * ``bucketed_cs01``: one tenor's par spread bumped at a time;
    * ``rec01``: +``recovery_bump`` recovery, spreads unchanged;
    * ``ir01``: +``rate_bump_bp`` on the zero rates, spreads unchanged;
    * ``jtd``: jump-to-default P&L, ``sign·N·(1−R) − MtM``.
    """
    trades = _as_trades(trades)
    base = _book_value(trades, curve)
    par = curve.par_spread(curve.tenors)
    up = _book_value(trades, _rebuild(curve, par + bump_bp))
    down_par = par - bump_bp
    if np.any(down_par <= 0):
        down = np.full_like(base, np.nan)
    else:
        down = _book_value(trades, _rebuild(curve, down_par))

    rec = _book_value(trades, _rebuild(curve, recovery=curve.recovery + recovery_bump))
    ir = _book_value(
        trades, _rebuild(curve, discount=curve.discount.shifted(rate_bump_bp * BP))
    )

    rows = []
    for j, tr in enumerate(trades):
        d = tr.details(curve)
        d.update(
            cs01=up[j] - base[j],
            cs01_down=down[j] - base[j],
            convexity=(up[j] - base[j]) + (down[j] - base[j]),
            rec01=rec[j] - base[j],
            ir01=ir[j] - base[j],
            jtd=tr.sign * tr.notional * (1.0 - curve.recovery) - base[j],
        )
        rows.append(d)
    table = pd.DataFrame(rows)

    bucket = {}
    for i, tenor in enumerate(curve.tenors):
        bumped = par.copy()
        bumped[i] += bump_bp
        bucket[tenor] = _book_value(trades, _rebuild(curve, bumped)) - base
    buckets = pd.DataFrame(bucket, index=[tr.name for tr in trades]).T
    buckets.index.name = "tenor"
    buckets["total"] = buckets.sum(axis=1)
    return CDSRiskReport(table, buckets, curve, float(bump_bp))


def spread_scenarios(
    trades: CDSTrade | Sequence[CDSTrade],
    curve: HazardCurve,
    shifts_bp=(-100, -50, -25, -10, 0, 10, 25, 50, 100, 200, 400),
    *,
    bump_bp: float = 1.0,
    relative: bool = False,
) -> pd.DataFrame:
    """Book P&L under parallel spread shifts: full revaluation vs Taylor.

    ``relative=True`` treats shifts as percentages of each par spread
    (``+50`` = spreads ×1.5).  Shifts taking a spread to zero or below are
    dropped.  ``linear`` uses CS01 per bp; ``quadratic`` adds the convexity.
    """
    trades = _as_trades(trades)
    par = curve.par_spread(curve.tenors)
    base = _book_value(trades, curve).sum()
    rep = cds_risk(trades, curve, bump_bp=bump_bp)
    cs01 = rep.trades["cs01"].sum() / bump_bp
    conv = rep.trades["convexity"].sum() / bump_bp**2
    rows = []
    for sh in np.asarray(shifts_bp, dtype=float):
        new = par * (1.0 + sh / 100.0) if relative else par + sh
        if np.any(new <= 0):
            continue
        move = float(np.mean(new - par))
        pnl = _book_value(trades, _rebuild(curve, new)).sum() - base
        lin = cs01 * move
        rows.append(
            {
                "shift": sh,
                "avg_spread_move_bp": move,
                "pnl": pnl,
                "linear": lin,
                "quadratic": lin + 0.5 * conv * move**2,
            }
        )
    out = pd.DataFrame(rows)
    out["linear_error"] = out["linear"] - out["pnl"]
    out["quadratic_error"] = out["quadratic"] - out["pnl"]
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def hazard_curve_plot(curve: HazardCurve, ax=None, horizon: float | None = None):
    """Forward hazard steps (left) and survival probability (right axis)."""
    fig, ax = _ax(ax)
    end = float(horizon or curve.tenors[-1])
    t = np.linspace(0.0, end, 400)[1:]
    edges = np.concatenate([[0.0], curve.tenors])
    ax.stairs(curve.hazards * 1e4, edges, color="#1f4e79", lw=2, label="forward hazard")
    ax.set_xlim(0, end)
    ax.set_xlabel("years")
    ax.set_ylabel("hazard (bp / year)")
    if curve.quotes is not None and curve.quotes["arbitrage"].any():
        bad = curve.quotes[curve.quotes["arbitrage"]]
        ax.scatter(
            bad["tenor"],
            bad["hazard"] * 1e4,
            color="#c0392b",
            zorder=5,
            label="floored (arbitrage)",
        )
    ax2 = ax.twinx()
    ax2.plot(t, curve.survival(t), color="#e67e22", lw=1.8, label="survival")
    ax2.set_ylabel("survival probability")
    ax2.set_ylim(0, 1.02)
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="lower left")
    ax.set_title(f"Hazard curve (R = {curve.recovery:.0%})")
    return fig, ax


def default_probability_plot(curve: HazardCurve, horizons=None, ax=None):
    """Cumulative PD line with conditional (per-period) PD bars."""
    fig, ax = _ax(ax)
    tab = default_probabilities(curve, horizons)
    widths = np.diff(np.concatenate([[0.0], tab["horizon"].to_numpy()]))
    ax.bar(
        tab["horizon"] - widths / 2,
        tab["conditional_pd"] * 100,
        width=widths * 0.8,
        color="#95a5a6",
        label="conditional PD in period",
    )
    ax.plot(
        tab["horizon"],
        tab["cumulative_pd"] * 100,
        marker="o",
        color="#c0392b",
        label="cumulative PD",
    )
    ax.set_xlabel("horizon (years)")
    ax.set_ylabel("probability (%)")
    ax.legend()
    ax.set_title("Risk-neutral default probabilities")
    return fig, ax


def cs01_ladder_plot(report: CDSRiskReport, ax=None):
    """Bucketed CS01 by tenor with the parallel CS01 for comparison."""
    fig, ax = _ax(ax)
    b = report.bucketed_cs01["total"]
    colors = np.where(b.to_numpy() >= 0, "#27ae60", "#c0392b")
    labels = [f"{t:g}y" for t in b.index]
    ax.bar(labels, b.to_numpy(), color=colors)
    par = report.trades["cs01"].sum()
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(
        f"Bucketed CS01 (+{report.bump_bp:g}bp): sum {b.sum():,.0f}, "
        f"parallel {par:,.0f}"
    )
    ax.set_xlabel("curve tenor")
    ax.set_ylabel("P&L per bump")
    return fig, ax


def spread_scenario_plot(scenarios: pd.DataFrame, ax=None):
    """Full-revaluation P&L vs CS01 and CS01 + convexity approximations."""
    fig, ax = _ax(ax)
    x = scenarios["avg_spread_move_bp"]
    ax.plot(x, scenarios["pnl"], marker="o", color="#1f4e79", label="full revaluation")
    ax.plot(x, scenarios["linear"], ls="--", color="#7f8c8d", label="CS01 linear")
    ax.plot(
        x, scenarios["quadratic"], ls=":", color="#e67e22", label="CS01 + convexity"
    )
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("average par spread move (bp)")
    ax.set_ylabel("P&L")
    ax.legend()
    ax.set_title("Spread scenarios")
    return fig, ax


def cds_dashboard(
    trades: CDSTrade | Sequence[CDSTrade],
    curve: HazardCurve,
    *,
    shifts_bp=(-100, -50, -25, 0, 25, 50, 100, 200, 400),
    figsize=(14, 10),
):
    """2×2 dashboard: hazard/survival, PDs, bucketed CS01, spread scenarios."""
    report = cds_risk(trades, curve)
    scen = spread_scenarios(trades, curve, shifts_bp)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    hazard_curve_plot(curve, ax=axes[0, 0])
    default_probability_plot(curve, ax=axes[0, 1])
    cs01_ladder_plot(report, ax=axes[1, 0])
    spread_scenario_plot(scen, ax=axes[1, 1])
    s = report.summary()
    fig.suptitle(
        f"CDS book: MtM {s['mtm']:,.0f} | CS01 {s['cs01']:,.0f} | "
        f"JTD {s['jtd']:,.0f} | Rec01 {s['rec01']:,.0f}"
    )
    fig.tight_layout()
    return fig, report, scen
