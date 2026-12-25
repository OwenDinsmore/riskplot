"""Option book Greeks and spot/vol scenario P&L ladders.

An options desk sees its risk through two lenses: the *Greeks* (local
sensitivities of the book to spot, volatility, time and rates) and the
*scenario ladder* (the book fully revalued on a grid of spot and volatility
shocks).  The Greeks are cheap and additive but only valid for small moves;
the ladder is exact but tells you nothing about *why*.  This module computes
both from one positions table, shows where the Taylor expansion of the Greeks
breaks down, and explains realised P&L by Greek.

Pricing model
-------------
European options under Black-Scholes-Merton with a continuous dividend /
carry yield ``q`` (``q = r`` gives Black-76 on a future):

``d1 = (ln(S/K) + (r - q + sigma^2/2) T) / (sigma sqrt(T))``, ``d2 = d1 - sigma sqrt(T)``

All Greeks are analytical, per unit of the underlying, in *natural* units:

- ``delta = dV/dS``, ``gamma = d2V/dS2``
- ``vega = dV/dsigma`` (per 1.00 of vol; divide by 100 for per vol point)
- ``theta = dV/dt`` (per year of calendar time, i.e. ``-dV/dT``)
- ``rho = dV/dr`` (per 1.00 of rate)
- ``vanna = d2V/dS dsigma``, ``volga = d2V/dsigma2``
- ``charm = d delta/dt`` (per year)

Options at or past expiry (``T <= 0``) are worth intrinsic value with a
step-function delta and zero higher-order Greeks.  ``stock`` positions have
value ``S`` and delta 1.

Positions
---------
A positions table (DataFrame or list of dicts) with columns

``type`` (``call``/``put``/``stock``), ``strike``, ``expiry`` (years),
``quantity``, ``spot``, ``vol`` and optionally ``underlying`` (default
``"U"``), ``multiplier`` (1), ``rate`` (0), ``div`` (0) and ``beta`` (1).

``beta`` maps a common market shock to each underlying: a ladder spot shock
of ``s`` moves underlying ``i`` by ``beta_i * s`` (relative).  Beta-weighted
delta is the book's delta in "market" units.

Dollar Greeks
-------------
:func:`book_greeks` reports position-scaled ("dollar") Greeks that read
directly as P&L:

- ``delta_1pct``: P&L for a +1% spot move from delta (``delta * S * 0.01``)
- ``gamma_1pct``: P&L from gamma for a 1% move (``0.5 * gamma * (0.01 S)^2``)
- ``vega_1pt``: P&L for +1 vol point (``vega * 0.01``)
- ``theta_1d``: P&L from one calendar day passing (``theta / 365``)
- ``rho_1bp``: P&L for +1bp in rates (``rho * 1e-4``)

Taylor approximation
--------------------
For a spot move ``dS``, vol move ``dv`` and elapsed time ``dt`` the
second-order expansion used by :func:`scenario_ladder` and
:func:`pnl_explain` is

``dV ~ delta dS + 1/2 gamma dS^2 + vega dv + vanna dS dv + 1/2 volga dv^2 + theta dt``

The ladder reports the full-revaluation P&L, the delta-only, delta-gamma and
full-Taylor approximations, and the approximation error so a reader can see
the region of the grid in which the Greeks can be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "bsm_price",
    "bsm_greeks",
    "implied_vol",
    "load_positions",
    "position_greeks",
    "book_greeks",
    "revalue",
    "LadderResult",
    "scenario_ladder",
    "spot_ladder",
    "PnLExplain",
    "pnl_explain",
    "greeks_profile",
    "ladder_heatmap",
    "spot_ladder_plot",
    "greeks_profile_plot",
    "pnl_explain_plot",
    "greeks_dashboard",
]

_TYPES = {"call", "put", "stock"}
_GREEKS = ["delta", "gamma", "vega", "theta", "rho", "vanna", "volga", "charm"]
_MIN_VOL = 1e-6


# ---------------------------------------------------------------------------
# Black-Scholes-Merton
# ---------------------------------------------------------------------------


def _arrays(*xs):
    return np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in xs])


def _is_call(kind) -> np.ndarray:
    k = np.asarray(kind)
    if k.dtype == bool:
        return k
    low = np.char.lower(k.astype(str))
    bad = ~np.isin(low, ["call", "put", "c", "p"])
    if np.any(bad):
        raise ValueError(f"option type must be 'call' or 'put', got {k[bad][:3]}")
    return np.isin(low, ["call", "c"])


def bsm_price(spot, strike, expiry, vol, rate=0.0, div=0.0, kind="call"):
    """Black-Scholes-Merton European option price (vectorised).

    ``kind`` is ``"call"``/``"put"`` (or a boolean array, True = call).
    Expired options (``expiry <= 0``) return intrinsic value.
    """
    S, K, T, v, r, q = _arrays(spot, strike, expiry, vol, rate, div)
    call = np.broadcast_to(_is_call(kind), S.shape)
    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("spot and strike must be positive")
    live = T > 0
    Tl = np.where(live, T, 1.0)
    vl = np.maximum(v, _MIN_VOL)
    sq = vl * np.sqrt(Tl)
    d1 = (np.log(S / K) + (r - q + 0.5 * vl**2) * Tl) / sq
    d2 = d1 - sq
    dfq, dfr = np.exp(-q * Tl), np.exp(-r * Tl)
    c = S * dfq * stats.norm.cdf(d1) - K * dfr * stats.norm.cdf(d2)
    p = K * dfr * stats.norm.cdf(-d2) - S * dfq * stats.norm.cdf(-d1)
    px = np.where(call, c, p)
    intrinsic = np.where(call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    out = np.where(live, px, intrinsic)
    return out if out.ndim else float(out)


def bsm_greeks(spot, strike, expiry, vol, rate=0.0, div=0.0, kind="call") -> dict:
    """Analytical BSM Greeks (see module docstring for units).

    Returns a dict of arrays (or floats for scalar input) keyed by
    ``price`` and each of ``delta, gamma, vega, theta, rho, vanna, volga,
    charm``.
    """
    S, K, T, v, r, q = _arrays(spot, strike, expiry, vol, rate, div)
    call = np.broadcast_to(_is_call(kind), S.shape)
    live = T > 0
    Tl = np.where(live, T, 1.0)
    vl = np.maximum(v, _MIN_VOL)
    sqT = np.sqrt(Tl)
    sq = vl * sqT
    d1 = (np.log(S / K) + (r - q + 0.5 * vl**2) * Tl) / sq
    d2 = d1 - sq
    dfq, dfr = np.exp(-q * Tl), np.exp(-r * Tl)
    pdf = stats.norm.pdf(d1)
    N = stats.norm.cdf

    delta = np.where(call, dfq * N(d1), dfq * (N(d1) - 1.0))
    gamma = dfq * pdf / (S * sq)
    vega = S * dfq * pdf * sqT
    common = -S * dfq * pdf * vl / (2.0 * sqT)
    theta = np.where(
        call,
        common - r * K * dfr * N(d2) + q * S * dfq * N(d1),
        common + r * K * dfr * N(-d2) - q * S * dfq * N(-d1),
    )
    rho = np.where(call, K * Tl * dfr * N(d2), -K * Tl * dfr * N(-d2))
    vanna = -dfq * pdf * d2 / vl
    volga = vega * d1 * d2 / vl
    charm_common = -dfq * pdf * (2.0 * (r - q) * Tl - d2 * sq) / (2.0 * Tl * sq)
    charm = np.where(call, q * dfq * N(d1), -q * dfq * N(-d1)) + charm_common

    price = bsm_price(S, K, T, v, r, q, call)
    itm = np.where(call, S > K, S < K).astype(float)
    exp_delta = np.where(call, itm, -itm)
    out = {"price": np.asarray(price, dtype=float)}
    for name, val in [
        ("delta", delta),
        ("gamma", gamma),
        ("vega", vega),
        ("theta", theta),
        ("rho", rho),
        ("vanna", vanna),
        ("volga", volga),
        ("charm", charm),
    ]:
        dead = exp_delta if name == "delta" else 0.0
        out[name] = np.where(live, val, dead)
    if out["price"].ndim == 0:
        return {k: float(x) for k, x in out.items()}
    return out


def implied_vol(
    price, spot, strike, expiry, rate=0.0, div=0.0, kind="call", tol=1e-10, max_iter=100
):
    """Implied volatility by safeguarded Newton (bisection fallback).

    Returns NaN where the price lies outside the no-arbitrage bounds or the
    option has expired.
    """
    P, S, K, T, r, q = _arrays(price, spot, strike, expiry, rate, div)
    call = np.broadcast_to(_is_call(kind), S.shape)
    shape = S.shape
    P, S, K, T, r, q = (x.ravel() for x in (P, S, K, T, r, q))
    call = call.ravel()
    lo_b = np.where(
        call,
        np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0),
        np.maximum(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0),
    )
    hi_b = np.where(call, S * np.exp(-q * T), K * np.exp(-r * T))
    ok = (T > 0) & (P > lo_b + 1e-14) & (P < hi_b - 1e-14)
    out = np.full(S.shape, np.nan)
    for i in np.flatnonzero(ok):
        lo, hi, x = 1e-6, 10.0, 0.3
        for _ in range(max_iter):
            g = bsm_greeks(S[i], K[i], T[i], x, r[i], q[i], bool(call[i]))
            f = g["price"] - P[i]
            if abs(f) < tol:
                break
            if f > 0:
                hi = x
            else:
                lo = x
            step = x - f / g["vega"] if g["vega"] > 1e-12 else np.nan
            x = step if lo < step < hi else 0.5 * (lo + hi)
            if hi - lo < 1e-14:
                break
        out[i] = x
    out = out.reshape(shape)
    return out if out.ndim else float(out)


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------


def load_positions(positions) -> pd.DataFrame:
    """Validate and normalise a positions table (see module docstring)."""
    df = pd.DataFrame(positions).copy()
    if df.empty:
        raise ValueError("positions table is empty")
    for col in ("type", "quantity", "spot"):
        if col not in df:
            raise ValueError(f"positions table needs a '{col}' column")
    df["type"] = df["type"].astype(str).str.lower().str.strip()
    bad = sorted(set(df["type"]) - _TYPES)
    if bad:
        raise ValueError(f"unknown position type(s) {bad}; use call/put/stock")
    opt = df["type"] != "stock"
    for col in ("strike", "expiry", "vol"):
        if col not in df:
            if opt.any():
                raise ValueError(f"option positions need a '{col}' column")
            df[col] = np.nan
    defaults = {
        "underlying": "U",
        "multiplier": 1.0,
        "rate": 0.0,
        "div": 0.0,
        "beta": 1.0,
    }
    for col, val in defaults.items():
        if col not in df:
            df[col] = val
        df[col] = df[col].fillna(val)
    df["underlying"] = df["underlying"].astype(str)
    num = [
        "quantity",
        "spot",
        "strike",
        "expiry",
        "vol",
        "multiplier",
        "rate",
        "div",
        "beta",
    ]
    for col in num:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    if (df["spot"] <= 0).any() or df["spot"].isna().any():
        raise ValueError("spot must be positive")
    o = df[opt]
    if o[["strike", "expiry", "vol"]].isna().any().any():
        raise ValueError("option positions need strike, expiry and vol")
    if (o["strike"] <= 0).any() or (o["vol"] < 0).any():
        raise ValueError("strikes must be positive and vols non-negative")
    spots = df.groupby("underlying")["spot"].nunique()
    if (spots > 1).any():
        raise ValueError(
            f"inconsistent spot within underlying(s) {list(spots[spots > 1].index)}"
        )
    return df.reset_index(drop=True)


def _unit_greeks(df: pd.DataFrame, spot=None) -> dict:
    """Per-unit price and Greeks (optionally at other spots)."""
    S = df["spot"].to_numpy() if spot is None else np.asarray(spot, dtype=float)
    opt = (df["type"] != "stock").to_numpy()
    n = len(df)
    out = {"price": S.astype(float).copy()}
    for g in _GREEKS:
        out[g] = np.zeros(n)
    out["delta"][:] = 1.0
    if opt.any():
        idx = np.flatnonzero(opt)
        vol = df["vol"].to_numpy()[idx]
        T = df["expiry"].to_numpy()[idx]
        g = bsm_greeks(
            S[idx],
            df["strike"].to_numpy()[idx],
            T,
            vol,
            df["rate"].to_numpy()[idx],
            df["div"].to_numpy()[idx],
            (df["type"].to_numpy()[idx] == "call"),
        )
        for k in out:
            out[k][idx] = np.asarray(g[k])
    return out


def position_greeks(positions) -> pd.DataFrame:
    """Per-position value and Greeks, scaled by ``quantity * multiplier``.

    Columns: ``value`` plus natural-unit position Greeks and the dollar
    Greeks described in the module docstring.
    """
    df = load_positions(positions)
    g = _unit_greeks(df)
    scale = (df["quantity"] * df["multiplier"]).to_numpy()
    S = df["spot"].to_numpy()
    out = df[["underlying", "type", "strike", "expiry", "quantity"]].copy()
    out["unit_price"] = g["price"]
    out["value"] = g["price"] * scale
    for k in _GREEKS:
        out[k] = g[k] * scale
    out["delta_1pct"] = out["delta"] * S * 0.01
    out["beta_delta_1pct"] = out["delta_1pct"] * df["beta"].to_numpy()
    out["gamma_1pct"] = 0.5 * out["gamma"] * (0.01 * S) ** 2
    out["vega_1pt"] = out["vega"] * 0.01
    out["theta_1d"] = out["theta"] / 365.0
    out["rho_1bp"] = out["rho"] * 1e-4
    return out


_DOLLAR = [
    "value",
    "delta_1pct",
    "beta_delta_1pct",
    "gamma_1pct",
    "vega_1pt",
    "theta_1d",
    "rho_1bp",
]


def book_greeks(positions, by: str = "underlying") -> pd.DataFrame:
    """Dollar Greeks aggregated by ``by`` (or the whole book if ``by=None``).

    Natural-unit Greeks (``delta``, ``gamma``, ...) are only additive within
    one underlying, so they are reported for per-underlying groups but the
    ``TOTAL`` row carries dollar Greeks only (natural ones are NaN when more
    than one underlying is present).
    """
    pg = position_greeks(positions)
    cols = _DOLLAR + _GREEKS
    if by is None:
        tot = pg[cols].sum().to_frame("BOOK").T
        if pg["underlying"].nunique() > 1:
            tot[_GREEKS] = np.nan
        return tot
    grp = pg.groupby(by)[cols].sum()
    total = grp.sum().to_frame("TOTAL").T
    if by != "underlying" or len(grp) > 1:
        if pg["underlying"].nunique() > 1:
            total[_GREEKS] = np.nan
    return pd.concat([grp, total])


def revalue(positions, spot_shock=0.0, vol_shift=0.0, dt=0.0) -> float:
    """Full-revaluation book value after a market move.

    ``spot_shock`` is a relative move applied as ``beta * spot_shock`` to each
    underlying, or a dict ``{underlying: relative move}``; ``vol_shift`` is an
    absolute vol change (0.05 = +5 points, scalar or dict); ``dt`` is elapsed
    time in years.
    """
    df = load_positions(positions)
    return float(_revalue(df, spot_shock, vol_shift, dt))


def _per_row(df, x, use_beta):
    if isinstance(x, dict):
        unknown = set(x) - set(df["underlying"])
        if unknown:
            raise ValueError(f"unknown underlying(s) {sorted(unknown)}")
        return df["underlying"].map(x).fillna(0.0).to_numpy(dtype=float)
    base = np.full(len(df), float(x))
    return base * df["beta"].to_numpy() if use_beta else base


def _revalue(df, spot_shock, vol_shift, dt):
    s = _per_row(df, spot_shock, True)
    v = _per_row(df, vol_shift, False)
    S = df["spot"].to_numpy() * (1.0 + s)
    if np.any(S <= 0):
        raise ValueError("spot shock drives a spot to zero or below")
    scale = (df["quantity"] * df["multiplier"]).to_numpy()
    price = _unit_greeks_shifted(df, S, v, dt)
    return float(np.sum(price * scale))


def _unit_greeks_shifted(df, S, v, dt):
    opt = (df["type"] != "stock").to_numpy()
    price = S.astype(float).copy()
    if opt.any():
        idx = np.flatnonzero(opt)
        vol = np.maximum(df["vol"].to_numpy()[idx] + v[idx], 0.0)
        price[idx] = bsm_price(
            S[idx],
            df["strike"].to_numpy()[idx],
            df["expiry"].to_numpy()[idx] - dt,
            vol,
            df["rate"].to_numpy()[idx],
            df["div"].to_numpy()[idx],
            df["type"].to_numpy()[idx] == "call",
        )
    return price


def _taylor_terms(df, s, v, dt) -> dict:
    """Per-term Taylor P&L (book total) for per-row relative spot moves ``s``."""
    g = _unit_greeks(df)
    scale = (df["quantity"] * df["multiplier"]).to_numpy()
    dS = df["spot"].to_numpy() * s
    return {
        "delta": float(np.sum(scale * g["delta"] * dS)),
        "gamma": float(np.sum(scale * 0.5 * g["gamma"] * dS**2)),
        "vega": float(np.sum(scale * g["vega"] * v)),
        "vanna": float(np.sum(scale * g["vanna"] * dS * v)),
        "volga": float(np.sum(scale * 0.5 * g["volga"] * v**2)),
        "theta": float(np.sum(scale * g["theta"] * dt)),
    }


# ---------------------------------------------------------------------------
# Scenario ladders
# ---------------------------------------------------------------------------


@dataclass
class LadderResult:
    """Spot x vol scenario grid of book P&L.

    All frames are indexed by vol shift (rows, absolute vol) and spot shock
    (columns, relative).  ``full`` is full revaluation; ``delta``,
    ``delta_gamma`` and ``taylor`` are the Greek approximations and
    ``error = taylor - full``.
    """

    spot_shocks: np.ndarray
    vol_shifts: np.ndarray
    horizon: float
    base_value: float
    full: pd.DataFrame
    delta: pd.DataFrame
    delta_gamma: pd.DataFrame
    taylor: pd.DataFrame

    @property
    def error(self) -> pd.DataFrame:
        return self.taylor - self.full

    def worst(self) -> dict:
        """Worst full-revaluation scenario."""
        stacked = self.full.stack()
        (vol, spot), loss = stacked.idxmin(), stacked.min()
        return {"spot_shock": float(spot), "vol_shift": float(vol), "pnl": float(loss)}

    def trust_region(self, tol: float) -> pd.DataFrame:
        """Boolean grid: where the Taylor error is within ``tol`` (absolute P&L)."""
        return self.error.abs() <= tol

    def summary(self) -> dict:
        w = self.worst()
        err = self.error.abs()
        return {
            "base_value": self.base_value,
            "worst_pnl": w["pnl"],
            "worst_spot_shock": w["spot_shock"],
            "worst_vol_shift": w["vol_shift"],
            "best_pnl": float(self.full.to_numpy().max()),
            "max_taylor_error": float(err.to_numpy().max()),
            "max_delta_gamma_error": float(
                (self.delta_gamma - self.full).abs().to_numpy().max()
            ),
            "horizon": self.horizon,
        }


def scenario_ladder(
    positions, spot_shocks=None, vol_shifts=None, horizon: float = 0.0
) -> LadderResult:
    """Revalue the book on a spot x vol grid (optionally after ``horizon`` years).

    Defaults: spot shocks -20%..+20% in 5% steps, vol shifts -10..+10 points in
    5-point steps.  Spot shocks are scaled by each position's ``beta``.
    """
    df = load_positions(positions)
    ss = np.asarray(
        (
            np.round(np.arange(-0.20, 0.2001, 0.05), 10)
            if spot_shocks is None
            else spot_shocks
        ),
        dtype=float,
    )
    vs = np.asarray(
        (
            np.round(np.arange(-0.10, 0.1001, 0.05), 10)
            if vol_shifts is None
            else vol_shifts
        ),
        dtype=float,
    )
    if ss.ndim != 1 or vs.ndim != 1 or ss.size == 0 or vs.size == 0:
        raise ValueError("spot_shocks and vol_shifts must be non-empty 1-D")
    if np.any(ss <= -1):
        raise ValueError("spot shocks must be > -100%")
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    base = _revalue(df, 0.0, 0.0, 0.0)
    beta = df["beta"].to_numpy()
    full = np.empty((vs.size, ss.size))
    dl, dg, ty = (np.empty_like(full) for _ in range(3))
    for i, v in enumerate(vs):
        for j, s in enumerate(ss):
            full[i, j] = _revalue(df, s, v, horizon) - base
            t = _taylor_terms(df, s * beta, np.full(len(df), v), horizon)
            dl[i, j] = t["delta"]
            dg[i, j] = t["delta"] + t["gamma"]
            ty[i, j] = sum(t.values())

    def frame(a):
        return pd.DataFrame(
            a,
            index=pd.Index(vs, name="vol_shift"),
            columns=pd.Index(ss, name="spot_shock"),
        )

    return LadderResult(
        ss, vs, float(horizon), base, frame(full), frame(dl), frame(dg), frame(ty)
    )


def spot_ladder(
    positions,
    spot_shocks=None,
    vol_shift: float = 0.0,
    horizon: float = 0.0,
    by_underlying: bool = False,
) -> pd.DataFrame:
    """One-dimensional spot ladder: full vs delta vs delta-gamma P&L.

    With ``by_underlying=True`` each underlying is shocked on its own (others
    held) and the full-revaluation P&L is reported per underlying column.
    """
    df = load_positions(positions)
    ss = np.asarray(
        (
            np.round(np.arange(-0.20, 0.2001, 0.025), 10)
            if spot_shocks is None
            else spot_shocks
        ),
        dtype=float,
    )
    base = _revalue(df, 0.0, 0.0, 0.0)
    if by_underlying:
        rows = {}
        for u in sorted(df["underlying"].unique()):
            rows[u] = [_revalue(df, {u: s}, vol_shift, horizon) - base for s in ss]
        out = pd.DataFrame(rows, index=pd.Index(ss, name="spot_shock"))
        out["total_separately"] = out.sum(axis=1)
        return out
    beta = df["beta"].to_numpy()
    recs = []
    for s in ss:
        t = _taylor_terms(df, s * beta, np.full(len(df), vol_shift), horizon)
        recs.append(
            {
                "spot_shock": s,
                "full": _revalue(df, s, vol_shift, horizon) - base,
                "delta": t["delta"],
                "delta_gamma": t["delta"] + t["gamma"],
                "taylor": sum(t.values()),
            }
        )
    return pd.DataFrame(recs).set_index("spot_shock")


# ---------------------------------------------------------------------------
# P&L explain
# ---------------------------------------------------------------------------


@dataclass
class PnLExplain:
    """Greek attribution of a realised move.  ``terms`` sum with ``unexplained``
    to ``actual`` exactly."""

    actual: float
    terms: dict
    by_underlying: pd.DataFrame

    @property
    def explained(self) -> float:
        return float(sum(self.terms.values()))

    @property
    def unexplained(self) -> float:
        return self.actual - self.explained

    def to_frame(self) -> pd.DataFrame:
        rows = dict(self.terms)
        rows["unexplained"] = self.unexplained
        rows["actual"] = self.actual
        return pd.Series(rows, name="pnl").to_frame()


def pnl_explain(positions, new_spot=None, vol_shift=0.0, dt: float = 0.0) -> PnLExplain:
    """Explain the full-revaluation P&L of a move by Greek.

    ``new_spot`` is a dict ``{underlying: new spot}`` (or a scalar for a
    single-underlying book); unlisted underlyings are unchanged.
    ``vol_shift`` is absolute (scalar or dict), ``dt`` in years.
    """
    df = load_positions(positions)
    spots = df.groupby("underlying")["spot"].first()
    if new_spot is None:
        new_spot = {}
    if not isinstance(new_spot, dict):
        if len(spots) != 1:
            raise ValueError(
                "pass new_spot as {underlying: spot} for multi-asset books"
            )
        new_spot = {spots.index[0]: float(new_spot)}
    unknown = set(new_spot) - set(spots.index)
    if unknown:
        raise ValueError(f"unknown underlying(s) {sorted(unknown)}")
    rel = {u: float(new_spot[u]) / spots[u] - 1.0 for u in new_spot}
    base = _revalue(df, 0.0, 0.0, 0.0)
    actual = _revalue(df, rel, vol_shift, dt) - base
    s = _per_row(df, rel, False)
    v = _per_row(df, vol_shift, False)
    terms = _taylor_terms(df, s, v, dt)
    recs = []
    for u in sorted(spots.index):
        sub = df[df["underlying"] == u].reset_index(drop=True)
        m = (df["underlying"] == u).to_numpy()
        t = _taylor_terms(sub, s[m], v[m], dt)
        a = _revalue(
            sub, {u: rel.get(u, 0.0)}, {u: v[m][0]} if m.any() else 0.0, dt
        ) - _revalue(sub, 0, 0, 0)
        recs.append(
            {"underlying": u, **t, "unexplained": a - sum(t.values()), "actual": a}
        )
    return PnLExplain(float(actual), terms, pd.DataFrame(recs).set_index("underlying"))


# ---------------------------------------------------------------------------
# Greeks profile
# ---------------------------------------------------------------------------


def greeks_profile(
    positions,
    underlying: str | None = None,
    spot_range=(-0.3, 0.3),
    n: int = 61,
    dt: float = 0.0,
) -> pd.DataFrame:
    """Book value and natural Greeks of one underlying across a range of spots.

    ``spot_range`` is relative to today's spot; other underlyings are held.
    """
    df = load_positions(positions)
    unders = df["underlying"].unique()
    if underlying is None:
        if len(unders) != 1:
            raise ValueError("choose an underlying for multi-asset books")
        underlying = unders[0]
    if underlying not in unders:
        raise ValueError(f"unknown underlying {underlying!r}")
    sub = df[df["underlying"] == underlying].reset_index(drop=True)
    s0 = float(sub["spot"].iloc[0])
    grid = s0 * (1.0 + np.linspace(spot_range[0], spot_range[1], n))
    if np.any(grid <= 0):
        raise ValueError("spot_range must keep spot positive")
    scale = (sub["quantity"] * sub["multiplier"]).to_numpy()
    shifted = sub.copy()
    shifted["expiry"] = shifted["expiry"] - dt
    recs = []
    for S in grid:
        g = _unit_greeks(shifted, spot=np.full(len(sub), S))
        rec = {"spot": S, "value": float(np.sum(g["price"] * scale))}
        for k in _GREEKS:
            rec[k] = float(np.sum(g[k] * scale))
        recs.append(rec)
    return pd.DataFrame(recs).set_index("spot")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize=(8, 5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def ladder_heatmap(
    result: LadderResult,
    which: str = "full",
    ax=None,
    title=None,
    annotate: bool = True,
    cmap: str = "RdYlGn",
):
    """Heatmap of a ladder grid (``full``, ``taylor``, ``delta_gamma``, ``error``)."""
    grids = {
        "full": result.full,
        "taylor": result.taylor,
        "delta_gamma": result.delta_gamma,
        "delta": result.delta,
        "error": result.error,
    }
    if which not in grids:
        raise ValueError(f"which must be one of {sorted(grids)}")
    g = grids[which]
    ax = _get_ax(ax)
    a = g.to_numpy()
    lim = float(np.nanmax(np.abs(a))) or 1.0
    im = ax.imshow(a, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto", origin="lower")
    ax.set_xticks(range(g.shape[1]))
    ax.set_xticklabels([f"{x:+.0%}" for x in g.columns], rotation=45)
    ax.set_yticks(range(g.shape[0]))
    ax.set_yticklabels([f"{y * 100:+.0f}" for y in g.index])
    ax.set_xlabel("spot shock")
    ax.set_ylabel("vol shift (points)")
    if annotate and a.size <= 200:
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{a[i, j]:,.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black",
                )
    ax.figure.colorbar(im, ax=ax, label="P&L")
    ax.set_title(title or f"Scenario ladder ({which.replace('_', '-')})")
    return ax


def spot_ladder_plot(ladder: pd.DataFrame, ax=None, title=None):
    """Full vs delta vs delta-gamma vs Taylor P&L across spot shocks."""
    ax = _get_ax(ax)
    x = ladder.index.to_numpy() * 100
    styles = {
        "full": ("-", 2.2),
        "delta": (":", 1.3),
        "delta_gamma": ("--", 1.3),
        "taylor": ("-.", 1.3),
    }
    for col in ladder.columns:
        ls, lw = styles.get(col, ("-", 1.5))
        ax.plot(x, ladder[col], ls, lw=lw, label=col.replace("_", "-"))
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("spot shock (%)")
    ax.set_ylabel("P&L")
    ax.legend()
    ax.set_title(title or "Spot ladder: full revaluation vs Greeks")
    return ax


def greeks_profile_plot(
    profile: pd.DataFrame, greeks=("delta", "gamma", "vega"), axes=None, title=None
):
    """Small multiples of book Greeks against spot (today's spot marked)."""
    greeks = list(greeks)
    if axes is None:
        _, axes = plt.subplots(1, len(greeks), figsize=(4 * len(greeks), 3.5))
    axes = np.atleast_1d(axes)
    mid = profile.index[len(profile) // 2]
    for ax, g in zip(axes, greeks):
        ax.plot(profile.index, profile[g])
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvline(mid, color="red", lw=0.8, ls="--")
        ax.set_title(g)
        ax.set_xlabel("spot")
    if title:
        axes[0].figure.suptitle(title)
    return axes


def pnl_explain_plot(explain: PnLExplain, ax=None, title=None):
    """Bar chart of P&L by Greek, unexplained residual and the actual total."""
    ax = _get_ax(ax)
    f = explain.to_frame()["pnl"]
    colors = ["tab:green" if v >= 0 else "tab:red" for v in f]
    colors[-2] = "grey"
    colors[-1] = "black"
    ax.bar(f.index, f.to_numpy(), color=colors)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("P&L")
    ax.tick_params(axis="x", rotation=30)
    ax.set_title(title or "P&L explain")
    return ax


def greeks_dashboard(
    positions, ladder: LadderResult | None = None, figsize=(14, 9), title=None
):
    """Four-panel view: full ladder, Taylor error, spot ladder and dollar Greeks."""
    df = load_positions(positions)
    if ladder is None:
        ladder = scenario_ladder(df)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ladder_heatmap(ladder, "full", ax=axes[0, 0])
    ladder_heatmap(
        ladder,
        "error",
        ax=axes[0, 1],
        cmap="coolwarm",
        title="Taylor approximation error",
    )
    spot_ladder_plot(spot_ladder(df), ax=axes[1, 0])
    bg = book_greeks(df)
    cols = ["delta_1pct", "gamma_1pct", "vega_1pt", "theta_1d"]
    tot = bg.loc["TOTAL", cols]
    axes[1, 1].bar(
        cols, tot.to_numpy(), color=["tab:green" if v >= 0 else "tab:red" for v in tot]
    )
    axes[1, 1].axhline(0, color="grey", lw=0.8)
    axes[1, 1].set_title("Book dollar Greeks")
    fig.suptitle(title or "Option book risk")
    fig.tight_layout()
    return fig
