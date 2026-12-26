"""Interest-rate risk of a fixed-income book.

How much does a portfolio of bonds (and liabilities) lose when rates move, and
*where on the curve* is that exposure?  This module values a book of fixed
cash flows off a zero curve and answers that question several ways:

- **DV01, duration and convexity** for a parallel shift of the curve, plus
  per-bond yield-to-maturity analytics (Macaulay/modified duration, yield
  convexity, clean/dirty price, accrued interest).
- **Key-rate DV01s (KR01)**: the DV01 split across key tenors with triangular
  ("tent") bumps.  The tents sum to one at every maturity, so the key-rate
  DV01s add up *exactly* to the parallel DV01.
- **Scenario P&L** under any curve shock (parallel, a ``{tenor: bp}`` shape or
  a callable), fully revalued and compared with the first- (duration) and
  second-order (duration + convexity) Taylor approximations.  The six
  standardised Basel IRRBB shocks (parallel up/down, steepener, flattener,
  short up/down) are built in, reported as a change in economic value of
  equity (EVE).
- **Curve PCA**: level/slope/curvature factors from a history of curve
  changes, the book's exposure to a one-standard-deviation move of each, and
  full-revaluation historical VaR / expected shortfall.
- **Cash-flow ladder**: inflows, outflows, net and cumulative gaps per tenor
  bucket (undiscounted and PV), the classic ALM repricing-gap view.

Conventions
-----------
The curve holds **continuously compounded zero rates** (decimals) at pillar
tenors in years, linearly interpolated with flat extrapolation.  Shocks are in
**basis points** of zero rate as a function of cash-flow time ``t``, so the
shocked discount factor is ``exp(-(z(t) + s(t) * 1e-4) t)``.  Under this
convention the derivatives are analytical:

``dPV/ds(t)`` per bp ``= -1e-4 * sum CF * DF * t``  and
``d2PV/ds2 = 1e-8 * sum CF * DF * t^2``,

so DV01 / KR01 are exact (no bump size), and the second-order approximation is
exact to second order for *any* shock shape.

DV01 is reported as the **gain for a 1bp fall** in rates (positive for a long
bond book), i.e. ``-dPV`` per +1bp.

Positions
---------
A positions table (DataFrame or list of dicts) with columns ``face`` (signed:
negative for a short or a liability), ``maturity`` (years), optional
``coupon`` (annual rate, default 0 = zero-coupon), ``freq`` (coupons per year,
default 2), ``quantity`` (default 1) and ``name``.  Coupons run backward from
maturity every ``1/freq`` years.

Alternatively pass a **cash-flow table** with columns ``time`` and ``amount``
(and optionally ``name``) — e.g. modelled deposit run-off — anywhere a book is
accepted.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "ZeroCurve",
    "load_positions",
    "cashflows",
    "present_value",
    "bond_analytics",
    "rate_sensitivities",
    "key_rate_dv01",
    "shock_function",
    "irrbb_scenarios",
    "scenario_pnl",
    "price_shift_profile",
    "CurvePCA",
    "curve_pca",
    "pca_exposure",
    "historical_var",
    "cashflow_ladder",
    "krd_plot",
    "scenario_plot",
    "price_shift_plot",
    "cashflow_ladder_plot",
    "pca_loadings_plot",
    "rate_risk_dashboard",
]

DEFAULT_KEY_TENORS = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)
DEFAULT_BUCKETS = (0, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, np.inf)
BP = 1e-4


# ---------------------------------------------------------------------------
# Curve
# ---------------------------------------------------------------------------


class ZeroCurve:
    """Continuously compounded zero curve, linear in zero rate, flat ends."""

    def __init__(self, tenors, rates):
        t = np.asarray(tenors, dtype=float).ravel()
        r = np.asarray(rates, dtype=float).ravel()
        if t.size == 0 or t.size != r.size:
            raise ValueError("tenors and rates must be non-empty and equal length")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise ValueError("tenors and rates must be finite")
        if np.any(t < 0):
            raise ValueError("tenors must be non-negative")
        order = np.argsort(t, kind="stable")
        t, r = t[order], r[order]
        if np.any(np.diff(t) == 0):
            raise ValueError("duplicate tenors")
        self.tenors = t
        self.rates = r

    @classmethod
    def flat(cls, rate: float) -> ZeroCurve:
        return cls([1.0], [rate])

    def zero(self, t) -> np.ndarray:
        return np.interp(np.asarray(t, dtype=float), self.tenors, self.rates)

    def discount(self, t, shock=None) -> np.ndarray:
        """Discount factors at ``t``, optionally under a shock (bp function)."""
        t = np.asarray(t, dtype=float)
        z = self.zero(t)
        if shock is not None:
            z = z + shock_function(shock)(t) * BP
        return np.exp(-z * t)

    def forward(self, t1, t2) -> np.ndarray:
        """Continuously compounded forward rate between ``t1`` and ``t2``."""
        t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
        return (self.zero(t2) * t2 - self.zero(t1) * t1) / (t2 - t1)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ZeroCurve({len(self.tenors)} pillars, {self.tenors[0]:g}-{self.tenors[-1]:g}y)"


def _curve(curve) -> ZeroCurve:
    if isinstance(curve, ZeroCurve):
        return curve
    if np.isscalar(curve):
        return ZeroCurve.flat(float(curve))
    if isinstance(curve, pd.Series):
        return ZeroCurve(curve.index.astype(float), curve.values)
    if isinstance(curve, Mapping):
        return ZeroCurve(list(curve.keys()), list(curve.values()))
    raise TypeError("curve must be a ZeroCurve, scalar rate, Series or {tenor: rate}")


# ---------------------------------------------------------------------------
# Positions and cash flows
# ---------------------------------------------------------------------------


def _is_flow_table(df: pd.DataFrame) -> bool:
    return {"time", "amount"}.issubset(df.columns)


def load_positions(positions) -> pd.DataFrame:
    """Validate a bond positions table and fill defaults."""
    df = pd.DataFrame(positions).copy()
    if df.empty:
        raise ValueError("positions is empty")
    for col in ("face", "maturity"):
        if col not in df.columns:
            raise ValueError(f"positions needs a '{col}' column")
    defaults = {"coupon": 0.0, "freq": 2, "quantity": 1.0}
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
        df[col] = df[col].fillna(val)
    if "name" not in df.columns:
        df["name"] = [f"pos{i}" for i in range(len(df))]
    df["name"] = df["name"].astype(str)
    if df["name"].duplicated().any():
        raise ValueError("position names must be unique")
    num = df[["face", "maturity", "coupon", "freq", "quantity"]].astype(float)
    if not np.all(np.isfinite(num.to_numpy())):
        raise ValueError("face/maturity/coupon/freq/quantity must be finite")
    if (num["maturity"] <= 0).any():
        raise ValueError("maturity must be positive (drop matured positions)")
    if (num["freq"] <= 0).any() or (num["freq"] % 1 != 0).any():
        raise ValueError("freq must be a positive integer")
    df[num.columns] = num
    df["freq"] = df["freq"].astype(int)
    return df.reset_index(drop=True)


def _bond_flows(row) -> tuple[np.ndarray, np.ndarray]:
    if row.coupon == 0:
        times = np.array([row.maturity])
    else:
        period = 1.0 / row.freq
        n = int(np.ceil(row.maturity * row.freq - 1e-9))
        times = row.maturity - period * np.arange(n)[::-1]
        times = times[times > 1e-12]
    notional = row.face * row.quantity
    amounts = np.full(times.size, notional * row.coupon / row.freq)
    amounts[-1] += notional
    return times, amounts


def cashflows(book) -> pd.DataFrame:
    """Cash-flow table (``name``, ``time``, ``amount``) for a book."""
    df = pd.DataFrame(book)
    if _is_flow_table(df):
        out = df.copy()
        if "name" not in out.columns:
            out["name"] = "flows"
        out["name"] = out["name"].astype(str)
        out["time"] = out["time"].astype(float)
        out["amount"] = out["amount"].astype(float)
        if not np.all(np.isfinite(out[["time", "amount"]].to_numpy())):
            raise ValueError("cash-flow time/amount must be finite")
        if (out["time"] < 0).any():
            raise ValueError("cash-flow times must be non-negative")
        return out[["name", "time", "amount"]].reset_index(drop=True)
    pos = load_positions(df)
    parts = []
    for row in pos.itertuples(index=False):
        t, a = _bond_flows(row)
        parts.append(pd.DataFrame({"name": row.name, "time": t, "amount": a}))
    return pd.concat(parts, ignore_index=True)


def _flows(book) -> pd.DataFrame:
    if isinstance(book, pd.DataFrame) and list(book.columns[:3]) == [
        "name",
        "time",
        "amount",
    ]:
        return book
    return cashflows(book)


def present_value(book, curve, shock=None, by_position: bool = False):
    """PV of the book (dirty), optionally under a curve shock."""
    cf = _flows(book)
    pv = cf["amount"].to_numpy() * _curve(curve).discount(cf["time"], shock)
    if by_position:
        return pd.Series(pv, index=cf.index).groupby(cf["name"], sort=False).sum()
    return float(pv.sum())


# ---------------------------------------------------------------------------
# Yield analytics per bond
# ---------------------------------------------------------------------------


def _ytm(times, amounts, price, freq) -> float:
    """Yield (compounded ``freq`` per year) that reprices the flows."""

    def f(y):
        return np.sum(amounts * (1 + y / freq) ** (-freq * times)) - price

    lo, hi = -0.99 * freq, 1.0
    flo, fhi = f(lo + 1e-9), f(hi)
    for _ in range(60):
        if np.sign(flo) != np.sign(fhi):
            break
        hi *= 2
        fhi = f(hi)
    else:
        return float("nan")
    a, b, fa = lo + 1e-9, hi, flo
    for _ in range(200):
        m = 0.5 * (a + b)
        fm = f(m)
        if abs(fm) < 1e-12 * max(abs(price), 1.0) or (b - a) < 1e-14:
            return float(m)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return float(0.5 * (a + b))


def bond_analytics(positions, curve) -> pd.DataFrame:
    """Per-bond price, accrued, YTM, durations, convexity and DV01.

    ``dirty``/``clean``/``accrued`` are per 100 of face; ``ytm`` is compounded
    at the bond's coupon frequency (annual for zeros with ``freq=1``).
    ``macaulay``/``modified``/``convexity`` are yield-based;
    ``fisher_weil`` and ``dv01`` are curve-based (zero-rate parallel shift).
    """
    pos = load_positions(positions)
    zc = _curve(curve)
    rows = []
    for row in pos.itertuples(index=False):
        t, a = _bond_flows(row)
        unit = a / (row.face * row.quantity) * 100.0
        df = zc.discount(t)
        dirty = float(np.sum(unit * df))
        period = 1.0 / row.freq
        accrued = 0.0
        if row.coupon != 0:
            accrued = max(100.0 * row.coupon / row.freq * (1 - t[0] / period), 0.0)
        y = _ytm(t, unit, dirty, row.freq)
        k = row.freq
        disc = (1 + y / k) ** (-k * t)
        pv_y = unit * disc
        mac = float(np.sum(t * pv_y) / dirty)
        modified = mac / (1 + y / k)
        conv = float(np.sum(pv_y * t * (t + 1 / k)) / (dirty * (1 + y / k) ** 2))
        fw = float(np.sum(t * unit * df) / dirty)
        rows.append(
            {
                "name": row.name,
                "maturity": row.maturity,
                "coupon": row.coupon,
                "dirty": dirty,
                "accrued": accrued,
                "clean": dirty - accrued,
                "ytm": y,
                "macaulay": mac,
                "modified": modified,
                "convexity": conv,
                "fisher_weil": fw,
                "market_value": dirty / 100.0 * row.face * row.quantity,
                "dv01": float(np.sum(t * a * df)) * BP,
            }
        )
    return pd.DataFrame(rows).set_index("name")


# ---------------------------------------------------------------------------
# Parallel and key-rate sensitivities
# ---------------------------------------------------------------------------


def rate_sensitivities(book, curve, by_position: bool = True) -> pd.DataFrame:
    """PV, DV01, Fisher-Weil duration and convexity (analytic, parallel).

    Duration and convexity are NaN where |PV| is ~0 (a hedged book has DV01 but
    no meaningful duration).  ``total`` row aggregates the book.
    """
    cf = _flows(book)
    t = cf["time"].to_numpy()
    pv = cf["amount"].to_numpy() * _curve(curve).discount(t)
    frame = pd.DataFrame({"name": cf["name"], "pv": pv, "d1": pv * t, "d2": pv * t * t})
    g = frame.groupby("name", sort=False)[["pv", "d1", "d2"]].sum()
    g.loc["total"] = g.sum()
    if not by_position:
        g = g.loc[["total"]]
    scale = np.maximum(np.abs(g["pv"]), 1e-12)
    tiny = np.abs(g["pv"]) < 1e-9 * max(1.0, float(np.abs(frame["pv"]).sum()))
    out = pd.DataFrame(index=g.index)
    out["pv"] = g["pv"]
    out["dv01"] = g["d1"] * BP
    out["duration"] = np.where(tiny, np.nan, g["d1"] / scale * np.sign(g["pv"]))
    out["convexity"] = np.where(tiny, np.nan, g["d2"] / scale * np.sign(g["pv"]))
    out["gamma_1bp"] = 0.5 * g["d2"] * BP**2
    return out


def _tents(t, keys) -> np.ndarray:
    """Tent weights (len(t) x len(keys)); rows sum to one."""
    t = np.asarray(t, dtype=float)
    keys = np.asarray(keys, dtype=float)
    eye = np.eye(keys.size)
    return np.column_stack([np.interp(t, keys, eye[i]) for i in range(keys.size)])


def key_rate_dv01(
    book,
    curve,
    key_tenors=DEFAULT_KEY_TENORS,
    by_position: bool = False,
    method: str = "analytic",
) -> pd.DataFrame:
    """Key-rate DV01s (gain per 1bp fall at each key tenor).

    Columns are key tenors.  Rows are positions (``by_position=True``) plus a
    ``total`` row.  ``method="bump"`` revalues with +/-1bp tents (central
    difference) as a check on the analytic result.
    """
    keys = np.asarray(sorted(float(k) for k in key_tenors))
    if keys.size == 0 or np.any(np.diff(keys) == 0):
        raise ValueError("key_tenors must be non-empty and distinct")
    cf = _flows(book)
    zc = _curve(curve)
    t = cf["time"].to_numpy()
    w = _tents(t, keys)
    if method == "analytic":
        pv = cf["amount"].to_numpy() * zc.discount(t)
        contrib = (pv * t)[:, None] * w * BP
    elif method == "bump":
        contrib = np.empty_like(w)
        a = cf["amount"].to_numpy()
        z = zc.zero(t)
        for j in range(keys.size):
            up = a * np.exp(-(z + w[:, j] * BP) * t)
            dn = a * np.exp(-(z - w[:, j] * BP) * t)
            contrib[:, j] = (dn - up) / 2
    else:
        raise ValueError("method must be 'analytic' or 'bump'")
    frame = pd.DataFrame(contrib, columns=keys)
    out = frame.groupby(cf["name"].to_numpy(), sort=False).sum()
    out.loc["total"] = out.sum()
    out.columns.name = "key_tenor"
    return out if by_position else out.loc[["total"]]


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def shock_function(shock) -> Callable[[np.ndarray], np.ndarray]:
    """Normalise a shock to a function ``t -> bp``.

    Accepts a scalar (parallel bp), ``{tenor: bp}`` / Series (linear, flat
    ends) or a callable.
    """
    if callable(shock):
        return lambda t: np.broadcast_to(
            np.asarray(shock(np.asarray(t, float)), float), np.shape(t)
        )
    if isinstance(shock, (int, float, np.number)) and not isinstance(shock, bool):
        v = float(shock)
        return lambda t: np.full(np.shape(t), v)
    if isinstance(shock, pd.Series):
        shock = dict(zip(shock.index.astype(float), shock.values))
    if isinstance(shock, Mapping):
        k = np.asarray(sorted(float(x) for x in shock))
        v = np.asarray([float(shock[x]) for x in sorted(shock, key=float)])
        if k.size == 0:
            raise ValueError("empty shock")
        return lambda t: np.interp(np.asarray(t, float), k, v)
    raise TypeError("shock must be a scalar, {tenor: bp}, Series or callable")


def irrbb_scenarios(
    parallel: float = 200.0, short: float = 300.0, long: float = 150.0, x: float = 4.0
) -> dict:
    """The six Basel IRRBB standardised shocks (bp functions of ``t``).

    Defaults are the USD shock sizes.  Short shocks decay as ``exp(-t/x)``;
    steepener ``= -0.65 short + 0.9 long``, flattener ``= 0.8 short - 0.6
    long`` (BCBS d368).  No post-shock rate floor is applied.
    """

    def s(t):
        return short * np.exp(-np.asarray(t, float) / x)

    def lg(t):
        return long * (1 - np.exp(-np.asarray(t, float) / x))

    return {
        "parallel_up": parallel,
        "parallel_down": -parallel,
        "steepener": lambda t: -0.65 * s(t) + 0.9 * lg(t),
        "flattener": lambda t: 0.8 * s(t) - 0.6 * lg(t),
        "short_up": s,
        "short_down": lambda t: -s(t),
    }


def scenario_pnl(book, curve, scenarios=None) -> pd.DataFrame:
    """Full-revaluation P&L per scenario vs Taylor approximations.

    ``scenarios`` maps names to shocks (see :func:`shock_function`); default is
    :func:`irrbb_scenarios`.  Columns: ``pnl`` (full), ``first_order``
    (duration), ``second_order`` (+ convexity), their errors, and
    ``pnl_pct`` of base PV.  Sorted worst first; ``attrs["worst"]`` holds the
    worst scenario name (the IRRBB delta-EVE).
    """
    if scenarios is None:
        scenarios = irrbb_scenarios()
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a non-empty mapping")
    cf = _flows(book)
    zc = _curve(curve)
    t = cf["time"].to_numpy()
    pv = cf["amount"].to_numpy() * zc.discount(t)
    base = float(pv.sum())
    rows = []
    for name, shock in scenarios.items():
        ds = shock_function(shock)(t) * BP
        full = float(np.sum(pv * (np.exp(-ds * t) - 1)))
        first = float(np.sum(-pv * t * ds))
        second = first + float(np.sum(0.5 * pv * (t * ds) ** 2))
        rows.append(
            {
                "scenario": name,
                "pnl": full,
                "first_order": first,
                "second_order": second,
                "first_order_error": first - full,
                "second_order_error": second - full,
                "pnl_pct": full / base * 100 if abs(base) > 1e-12 else np.nan,
            }
        )
    out = pd.DataFrame(rows).set_index("scenario").sort_values("pnl")
    out.attrs["base_pv"] = base
    out.attrs["worst"] = out.index[0]
    return out


def price_shift_profile(book, curve, shifts_bp=None) -> pd.DataFrame:
    """PV change across parallel shifts: full vs duration vs duration+convexity."""
    if shifts_bp is None:
        shifts_bp = np.linspace(-300, 300, 61)
    shifts = np.asarray(shifts_bp, float)
    res = scenario_pnl(book, curve, {float(s): float(s) for s in shifts})
    res = res.sort_index()
    res.index.name = "shift_bp"
    return res[["pnl", "first_order", "second_order"]]


# ---------------------------------------------------------------------------
# Curve PCA and historical VaR
# ---------------------------------------------------------------------------


@dataclass
class CurvePCA:
    """Principal components of curve changes (bp)."""

    loadings: pd.DataFrame  # tenor x PC, unit-norm columns
    explained: pd.Series  # variance ratio per PC
    std: pd.Series  # bp std of each PC score (per period)
    scores: pd.DataFrame  # period x PC

    def shock(self, pc: str, n_std: float = 1.0) -> Callable:
        """A ``t -> bp`` shock for an ``n_std`` move of component ``pc``."""
        load = self.loadings[pc]
        k = load.index.to_numpy(float)
        v = load.to_numpy() * self.std[pc] * n_std
        return lambda t: np.interp(np.asarray(t, float), k, v)


def _changes(changes) -> pd.DataFrame:
    df = pd.DataFrame(changes).astype(float)
    df.columns = df.columns.astype(float)
    df = df.sort_index(axis=1).dropna()
    if df.shape[0] < 3 or df.shape[1] < 2:
        raise ValueError("need at least 3 complete periods and 2 tenors of changes")
    return df


def curve_pca(changes, n_components: int = 3) -> CurvePCA:
    """PCA of curve changes (DataFrame: periods x tenors in years, values bp).

    Signs are fixed so PC1 (level) has positive average loading, PC2 (slope)
    rises with tenor and PC3 (curvature) is positive in the belly.
    """
    df = _changes(changes)
    x = df.to_numpy()
    xc = x - x.mean(axis=0)
    cov = np.cov(xc, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.clip(vals[order], 0, None), vecs[:, order]
    n = min(n_components, vecs.shape[1])
    vecs = vecs[:, :n]
    tenors = df.columns.to_numpy(float)
    for i in range(n):
        v = vecs[:, i]
        if i == 0:
            s = np.sign(v.sum())
        elif i == 1:
            s = np.sign(v[-1] - v[0])
        else:
            mid = (tenors >= np.quantile(tenors, 0.25)) & (
                tenors <= np.quantile(tenors, 0.75)
            )
            s = np.sign(v[mid].mean() - v[~mid].mean()) if (~mid).any() else 1.0
        vecs[:, i] = v * (s if s != 0 else 1.0)
    names = [f"PC{i + 1}" for i in range(n)]
    total = vals.sum()
    return CurvePCA(
        loadings=pd.DataFrame(vecs, index=tenors, columns=names),
        explained=pd.Series(vals[:n] / total if total > 0 else np.nan, index=names),
        std=pd.Series(np.sqrt(vals[:n]), index=names),
        scores=pd.DataFrame(xc @ vecs, index=df.index, columns=names),
    )


def pca_exposure(book, curve, pca: CurvePCA, n_std: float = 1.0) -> pd.DataFrame:
    """P&L for an ``n_std`` move of each principal component (full and linear)."""
    scen = {pc: pca.shock(pc, n_std) for pc in pca.loadings.columns}
    res = scenario_pnl(book, curve, scen).loc[list(pca.loadings.columns)]
    res["explained"] = pca.explained
    res["std_bp"] = pca.std
    return res[["pnl", "first_order", "second_order", "explained", "std_bp"]]


def historical_var(
    book, curve, changes, alpha: float = 0.99, horizon_scale: float = 1.0
) -> dict:
    """Full-revaluation historical VaR / ES of the book under past curve changes.

    Each row of ``changes`` (bp, tenors in columns) is applied as a shock
    (interpolated across cash-flow times, scaled by ``horizon_scale``, e.g.
    ``sqrt(10)`` for a 10-day horizon from daily changes).  Returns ``var``
    and ``es`` as positive losses, the P&L series and the worst period.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    df = _changes(changes)
    cf = _flows(book)
    zc = _curve(curve)
    t = cf["time"].to_numpy()
    pv = cf["amount"].to_numpy() * zc.discount(t)
    w = _tents(t, df.columns.to_numpy(float))  # flows x tenors
    shocks = df.to_numpy() @ w.T * BP * horizon_scale  # periods x flows
    pnl = pd.Series((pv * (np.exp(-shocks * t) - 1)).sum(axis=1), index=df.index)
    q = float(np.quantile(pnl, 1 - alpha, method="lower"))
    tail = pnl[pnl <= q]
    return {
        "var": -q,
        "es": -float(tail.mean()),
        "pnl": pnl,
        "worst": pnl.idxmin(),
        "n": int(pnl.size),
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# Cash-flow ladder
# ---------------------------------------------------------------------------


def cashflow_ladder(book, curve=None, buckets=DEFAULT_BUCKETS) -> pd.DataFrame:
    """Inflows, outflows, net and cumulative gap per tenor bucket.

    Buckets are ``(lo, hi]`` intervals in years (``t = 0`` falls in the first).
    PV columns are added when a curve is given.
    """
    edges = np.asarray(buckets, float)
    if edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("buckets must be increasing with at least two edges")
    cf = _flows(book).copy()
    if (cf["time"] > edges[-1]).any() or (cf["time"] < edges[0]).any():
        raise ValueError("cash flows fall outside the bucket edges")
    labels = [
        f"{_fmt(lo)}-{_fmt(hi)}" if np.isfinite(hi) else f"{_fmt(lo)}+"
        for lo, hi in zip(edges[:-1], edges[1:])
    ]
    idx = np.clip(np.searchsorted(edges, cf["time"], side="left") - 1, 0, None)
    cf["bucket"] = pd.Categorical.from_codes(idx, labels)
    a = cf["amount"]
    cf["inflow"] = a.clip(lower=0)
    cf["outflow"] = a.clip(upper=0)
    cols = ["inflow", "outflow"]
    if curve is not None:
        cf["pv"] = a * _curve(curve).discount(cf["time"])
        cols.append("pv")
    out = cf.groupby("bucket", observed=False)[cols].sum()
    out.insert(2, "net", out["inflow"] + out["outflow"])
    out.insert(3, "cumulative", out["net"].cumsum())
    if curve is not None:
        out["cumulative_pv"] = out["pv"].cumsum()
    return out


def _fmt(x: float) -> str:
    return f"{x:g}y" if x >= 1 or x == 0 else f"{x * 12:g}m"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def krd_plot(krd: pd.DataFrame, ax=None, title=None):
    """Bars of key-rate DV01 by tenor; stacked by position if several rows."""
    fig, ax = _get_ax(ax)
    data = krd.drop(index="total", errors="ignore")
    if data.empty:
        data = krd
    x = np.arange(data.shape[1])
    pos_base = np.zeros(data.shape[1])
    neg_base = np.zeros(data.shape[1])
    cmap = plt.get_cmap("tab10")
    for i, (name, row) in enumerate(data.iterrows()):
        v = row.to_numpy(float)
        base = np.where(v >= 0, pos_base, neg_base)
        ax.bar(x, v, bottom=base, color=cmap(i % 10), label=str(name), width=0.7)
        pos_base += np.clip(v, 0, None)
        neg_base += np.clip(v, None, 0)
    if "total" in krd.index and data.shape[0] > 1:
        ax.plot(x, krd.loc["total"].to_numpy(float), "k_", ms=18, mew=2, label="net")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}y" for c in data.columns])
    ax.set_xlabel("key tenor")
    ax.set_ylabel("KR01 (gain per 1bp fall)")
    total = krd.loc["total"].sum() if "total" in krd.index else data.to_numpy().sum()
    ax.set_title(title or f"Key-rate DV01 (total {total:,.0f})")
    if data.shape[0] > 1 or "total" not in data.index:
        ax.legend(fontsize=8)
    return fig, ax


def scenario_plot(res: pd.DataFrame, ax=None, title=None):
    """Horizontal bars of full-revaluation P&L with Taylor approximations."""
    fig, ax = _get_ax(ax)
    y = np.arange(len(res))
    colors = np.where(res["pnl"] < 0, "#c0392b", "#2e86c1")
    ax.barh(y, res["pnl"], color=colors, height=0.6, label="full revaluation")
    ax.plot(res["first_order"], y, "kx", label="duration only")
    ax.plot(res["second_order"], y, "o", mfc="none", mec="k", label="+ convexity")
    ax.set_yticks(y)
    ax.set_yticklabels([str(i) for i in res.index])
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_xlabel("P&L (change in economic value)")
    ax.set_title(title or "Curve scenario P&L")
    ax.legend(fontsize=8)
    return fig, ax


def price_shift_plot(profile: pd.DataFrame, ax=None, title=None):
    """PV change vs parallel shift: exact, duration and duration+convexity."""
    fig, ax = _get_ax(ax)
    x = profile.index.to_numpy(float)
    ax.plot(x, profile["pnl"], "k-", lw=2, label="full revaluation")
    ax.plot(x, profile["first_order"], "--", label="duration")
    ax.plot(x, profile["second_order"], ":", lw=2, label="duration + convexity")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(0, color="0.5", lw=0.8)
    ax.set_xlabel("parallel shift (bp)")
    ax.set_ylabel("P&L")
    ax.set_title(title or "Price-shift profile")
    ax.legend(fontsize=8)
    return fig, ax


def cashflow_ladder_plot(ladder: pd.DataFrame, ax=None, title=None, pv=False):
    """Inflow/outflow bars per bucket with the cumulative gap line."""
    fig, ax = _get_ax(ax, figsize=(9, 5))
    x = np.arange(len(ladder))
    ax.bar(x, ladder["inflow"], color="#2e86c1", label="inflows", width=0.7)
    ax.bar(x, ladder["outflow"], color="#c0392b", label="outflows", width=0.7)
    ax.plot(x, ladder["net"], "k_", ms=16, mew=2, label="net")
    cum = "cumulative_pv" if pv and "cumulative_pv" in ladder else "cumulative"
    ax.plot(x, ladder[cum], "o-", color="#7d3c98", label=cum.replace("_", " "))
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in ladder.index], rotation=45, ha="right")
    ax.set_ylabel("cash flow")
    ax.set_title(title or "Cash-flow ladder and cumulative gap")
    ax.legend(fontsize=8)
    return fig, ax


def pca_loadings_plot(pca: CurvePCA, ax=None, title=None):
    """Loadings of each PC across tenors (labelled with variance explained)."""
    fig, ax = _get_ax(ax)
    for pc in pca.loadings.columns:
        ax.plot(
            pca.loadings.index,
            pca.loadings[pc],
            "o-",
            label=f"{pc} ({pca.explained[pc]:.0%}, sd {pca.std[pc]:.1f}bp)",
        )
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("tenor (years)")
    ax.set_ylabel("loading")
    ax.set_title(title or "Curve PCA loadings")
    ax.legend(fontsize=8)
    return fig, ax


def rate_risk_dashboard(book, curve, scenarios=None, key_tenors=DEFAULT_KEY_TENORS):
    """Four-panel summary: KR01, scenarios, price-shift profile, ladder."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    krd_plot(key_rate_dv01(book, curve, key_tenors, by_position=True), ax=axes[0, 0])
    scenario_plot(scenario_pnl(book, curve, scenarios), ax=axes[0, 1])
    price_shift_plot(price_shift_profile(book, curve), ax=axes[1, 0])
    cashflow_ladder_plot(cashflow_ladder(book, curve), ax=axes[1, 1])
    sens = rate_sensitivities(book, curve, by_position=False).iloc[0]
    fig.suptitle(
        f"Rate risk — PV {sens['pv']:,.0f}, DV01 {sens['dv01']:,.0f}, "
        f"duration {sens['duration']:.2f}, convexity {sens['convexity']:.1f}"
    )
    fig.tight_layout()
    return fig
