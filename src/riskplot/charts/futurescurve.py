"""Futures term-structure risk: carry, roll-down, the Samuelson effect and curve factors.

A commodity (or any futures) position is exposed to more than the spot price.
Holding a rolled futures contract earns the *roll-down* along the curve - the
carry that contango eats and backwardation pays - and it is exposed to moves
of the whole term structure, whose front end is usually far more volatile
than the back (the Samuelson effect).  This module measures those pieces from
a panel of daily futures settlements.

Input is a long panel with one row per (date, contract): columns ``date``,
``expiry`` and ``price`` (names configurable).  Time to maturity ``tau`` is
``(expiry - date)`` in years of 365.25 days; curves are interpolated linearly
in log price against ``tau``.

Curve
    :func:`constant_maturity` - constant-maturity price series at fixed
    tenors, interpolated in log price (NaN outside the listed range unless
    ``extrapolate=True``).
    :func:`carry` - annualised roll yield between two listed contracts
    ``(ln F_near - ln F_far) / (tau_far - tau_near)`` per date, with a
    contango / backwardation state.  Positive means backwardation.
    :func:`implied_convenience_yield` - net convenience yield
    ``r - ln(F/S) / tau`` implied by cost of carry.

Returns
    :func:`rolled_returns` - daily log return of a rolled position (hold the
    ``rank``-th contract with more than ``roll_days`` calendar days to expiry)
    split *exactly* into a fixed-maturity curve move and a roll-down term:
    ``ln F_{t+1}(c) - ln F_t(c) = [ln F~_{t+1}(tau_t) - ln F_t(c)]
    + [ln F_{t+1}(c) - ln F~_{t+1}(tau_t)]`` where ``F~_{t+1}`` is the next
    day's interpolated curve.
    :func:`decomposition_summary` - annualised mean of each piece with
    Newey-West t-statistics and its share of the total.

Risk
    :func:`samuelson` - volatility of daily log returns by maturity bucket with
    chi-square CIs, a weighted fit of ``sigma(tau) = s_inf + (s_0 - s_inf)
    e^{-kappa tau}`` and a weighted test that log vol falls with maturity.
    :func:`curve_pca` - principal components of daily constant-maturity log
    changes (level / slope / curvature loadings with fixed signs).
    :func:`spread_risk` - outright vs calendar-spread vs min-variance hedged
    volatility, historical VaR and ES.

Simulation
    :func:`simulate_schwartz` - one-factor Schwartz (1997) mean-reverting
    log spot with closed-form futures, for examples and tests.  Its
    fixed-maturity return vol is exactly ``sigma e^{-kappa tau}``.

Plots
    :func:`term_structure_plot`, :func:`carry_plot`,
    :func:`decomposition_plot`, :func:`samuelson_plot`, :func:`pca_plot`,
    :func:`futures_dashboard`.

References: Samuelson (1965); Schwartz (1997); Gorton and Rouwenhorst (2006)
and Erb and Harvey (2006) on roll returns; Koijen, Moskowitz, Pedersen and
Vrugt (2018) on carry; Litterman and Scheinkman (1991) for curve PCA.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "prepare_panel",
    "constant_maturity",
    "carry",
    "implied_convenience_yield",
    "rolled_returns",
    "decomposition_summary",
    "samuelson",
    "curve_pca",
    "spread_risk",
    "simulate_schwartz",
    "schwartz_log_futures",
    "term_structure_plot",
    "carry_plot",
    "decomposition_plot",
    "samuelson_plot",
    "pca_plot",
    "futures_dashboard",
]

_YEAR = 365.25


# ---------------------------------------------------------------------------
# Panel handling
# ---------------------------------------------------------------------------


def _naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert(None)
    return s.dt.normalize()


def prepare_panel(
    panel: pd.DataFrame,
    date: str = "date",
    expiry: str = "expiry",
    price: str = "price",
) -> pd.DataFrame:
    """Normalise a long futures panel to ``date, expiry, price, tau, logp``.

    Drops non-positive / missing prices and contracts at or past expiry;
    raises on duplicate (date, expiry) rows.
    """
    missing = [c for c in (date, expiry, price) if c not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing columns: {missing}")
    df = pd.DataFrame(
        {
            "date": _naive(panel[date]),
            "expiry": _naive(panel[expiry]),
            "price": pd.to_numeric(panel[price], errors="coerce").astype(float),
        }
    )
    df = df[np.isfinite(df["price"]) & (df["price"] > 0)]
    if df.duplicated(["date", "expiry"]).any():
        raise ValueError("panel has duplicate (date, expiry) rows")
    days = (df["expiry"] - df["date"]).dt.total_seconds() / 86400.0
    df["days"] = days
    df["tau"] = days / _YEAR
    df = df[df["days"] > 0].copy()
    df["logp"] = np.log(df["price"])
    return df.sort_values(["date", "expiry"]).reset_index(drop=True)


def _ensure(panel, **cols) -> pd.DataFrame:
    if {"tau", "logp", "days"}.issubset(panel.columns) and not cols:
        return panel
    return prepare_panel(panel, **cols)


def _interp(tau: np.ndarray, logp: np.ndarray, x, extrapolate: bool):
    """Linear interpolation of log price in tau; returns (values, outside)."""
    x = np.atleast_1d(np.asarray(x, float))
    outside = (x < tau[0] - 1e-12) | (x > tau[-1] + 1e-12)
    if len(tau) == 1:
        vals = np.full(x.shape, logp[0])
    else:
        vals = np.interp(x, tau, logp)  # flat beyond the ends
    if not extrapolate:
        vals = np.where(outside, np.nan, vals)
    return vals, outside


def constant_maturity(
    panel: pd.DataFrame,
    taus=(1 / 12, 0.25, 0.5, 1.0),
    extrapolate: bool = False,
) -> pd.DataFrame:
    """Constant-maturity prices (index date, one column per tenor in years)."""
    df = _ensure(panel)
    taus = np.asarray(taus, float)
    out = {}
    for d, g in df.groupby("date", sort=True):
        vals, _ = _interp(g["tau"].to_numpy(), g["logp"].to_numpy(), taus, extrapolate)
        out[d] = np.exp(vals)
    res = pd.DataFrame.from_dict(out, orient="index", columns=list(taus))
    res.index.name = "date"
    return res


def carry(
    panel: pd.DataFrame,
    legs: tuple[int, int] = (1, 2),
    min_days: float = 0.0,
    flat_tol: float = 0.0,
) -> pd.DataFrame:
    """Annualised roll yield between the ``legs`` nearest contracts per date.

    ``legs`` are 1-based ranks among contracts with more than ``min_days``
    calendar days to expiry.  ``roll_yield > flat_tol`` is backwardation,
    ``< -flat_tol`` contango.
    """
    n1, n2 = legs
    if not (1 <= n1 < n2):
        raise ValueError("legs must be increasing 1-based ranks, e.g. (1, 2)")
    df = _ensure(panel)
    rows = []
    for d, g in df.groupby("date", sort=True):
        g = g[g["days"] > min_days]
        if len(g) < n2:
            continue
        a, b = g.iloc[n1 - 1], g.iloc[n2 - 1]
        ry = (a["logp"] - b["logp"]) / (b["tau"] - a["tau"])
        state = (
            "backwardation"
            if ry > flat_tol
            else ("contango" if ry < -flat_tol else "flat")
        )
        rows.append(
            {
                "date": d,
                "near_expiry": a["expiry"],
                "far_expiry": b["expiry"],
                "near_price": a["price"],
                "far_price": b["price"],
                "roll_yield": ry,
                "state": state,
            }
        )
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def implied_convenience_yield(futures, spot, tau, rate):
    """Net convenience yield (less storage) implied by ``F = S e^{(r-y) tau}``."""
    futures, spot, tau, rate = (
        np.asarray(v, float) for v in (futures, spot, tau, rate)
    )
    if np.any(tau <= 0):
        raise ValueError("tau must be positive")
    return rate - np.log(futures / spot) / tau


# ---------------------------------------------------------------------------
# Rolled returns and their decomposition
# ---------------------------------------------------------------------------


def rolled_returns(
    panel: pd.DataFrame, roll_days: float = 5, rank: int = 1
) -> pd.DataFrame:
    """Daily returns of a rolled futures position, split into curve move + roll-down.

    On each date ``t`` the position holds the ``rank``-th nearest contract with
    more than ``roll_days`` calendar days to expiry; its log return to the next
    date is split exactly as described in the module docstring.  ``extrapolated``
    marks days where ``tau_t`` lay beyond the next day's curve (flat
    extrapolation, so the whole return is booked as curve move).
    """
    if rank < 1:
        raise ValueError("rank must be >= 1")
    df = _ensure(panel)
    groups = {d: g for d, g in df.groupby("date", sort=True)}
    dates = sorted(groups)
    rows = []
    prev = None
    for t0, t1 in zip(dates[:-1], dates[1:]):
        g0 = groups[t0]
        elig = g0[g0["days"] > roll_days]
        if len(elig) < rank:
            prev = None
            continue
        c = elig.iloc[rank - 1]
        g1 = groups[t1]
        nxt = g1[g1["expiry"] == c["expiry"]]
        if nxt.empty:
            prev = None
            continue
        lp1 = float(nxt["logp"].iloc[0])
        val, outside = _interp(
            g1["tau"].to_numpy(), g1["logp"].to_numpy(), c["tau"], extrapolate=True
        )
        fixed = float(val[0])
        rows.append(
            {
                "date": t1,
                "expiry": c["expiry"],
                "tau": c["tau"],
                "ret": lp1 - c["logp"],
                "curve_move": fixed - c["logp"],
                "roll_down": lp1 - fixed,
                "rolled": prev is not None and c["expiry"] != prev,
                "extrapolated": bool(outside[0]),
            }
        )
        prev = c["expiry"]
    if not rows:
        return pd.DataFrame(
            columns=["expiry", "tau", "ret", "curve_move", "roll_down", "rolled"]
        )
    return pd.DataFrame(rows).set_index("date")


def _newey_west_se(x: np.ndarray, lags: int | None = None) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2 / 9)))
    e = x - x.mean()
    lrv = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(lrv, 0.0) / n))


def decomposition_summary(
    rolled: pd.DataFrame, periods_per_year: float = 252, lags: int | None = None
) -> pd.DataFrame:
    """Annualised mean, Newey-West t-stat and share of total for each component."""
    rows = []
    total = rolled["ret"].mean() if len(rolled) else np.nan
    for col in ("ret", "curve_move", "roll_down"):
        x = rolled[col].to_numpy(float)
        m = x.mean() if len(x) else np.nan
        se = _newey_west_se(x, lags)
        rows.append(
            {
                "component": col,
                "ann_mean": m * periods_per_year,
                "ann_vol": (
                    x.std(ddof=1) * np.sqrt(periods_per_year) if len(x) > 1 else np.nan
                ),
                "t_stat": m / se if se and se > 0 else np.nan,
                "share": m / total if np.isfinite(total) and total != 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("component")


# ---------------------------------------------------------------------------
# Samuelson effect
# ---------------------------------------------------------------------------


def _contract_returns(df: pd.DataFrame, time: str, periods_per_year: float):
    df = df.sort_values(["expiry", "date"])
    same = df["expiry"].eq(df["expiry"].shift())
    r = df["logp"].diff()
    if time == "trading":
        dt = np.full(len(df), 1.0 / periods_per_year)
    elif time == "calendar":
        dt = (df["date"].diff().dt.total_seconds() / 86400.0 / _YEAR).to_numpy()
    else:
        raise ValueError("time must be 'trading' or 'calendar'")
    tau0 = df["tau"].shift()
    out = pd.DataFrame({"r": r, "dt": dt, "tau": tau0})[same.to_numpy()]
    return out[np.isfinite(out["r"]) & (out["dt"] > 0)]


def _vol_curve(tau, s0, s_inf, kappa):
    return s_inf + (s0 - s_inf) * np.exp(-kappa * tau)


def samuelson(
    panel: pd.DataFrame,
    bins=6,
    time: str = "trading",
    periods_per_year: float = 252,
    alpha: float = 0.05,
    min_obs: int = 20,
) -> dict:
    """Return volatility by maturity bucket and a Samuelson-effect fit.

    Vol is ``sqrt(mean(r^2 / dt))`` (zero-mean, annualised); the CI assumes
    normal returns (``n m / sigma^2 ~ chi2_n``).  ``time='trading'`` counts each
    observation as ``1/periods_per_year``; ``'calendar'`` uses actual days.
    """
    df = _ensure(panel)
    rr = _contract_returns(df, time, periods_per_year)
    if rr.empty:
        raise ValueError("no same-contract consecutive returns in panel")
    if np.isscalar(bins):
        edges = np.linspace(rr["tau"].min(), rr["tau"].max() + 1e-9, int(bins) + 1)
    else:
        edges = np.asarray(bins, float)
    rr = rr.assign(bucket=pd.cut(rr["tau"], edges, include_lowest=True))
    rows = []
    for b, g in rr.groupby("bucket", observed=True):
        n = len(g)
        if n < min_obs:
            continue
        m = float(np.mean(g["r"] ** 2 / g["dt"]))
        lo = np.sqrt(n * m / stats.chi2.ppf(1 - alpha / 2, n))
        hi = np.sqrt(n * m / stats.chi2.ppf(alpha / 2, n))
        rows.append(
            {
                "tau_lo": b.left,
                "tau_hi": b.right,
                "tau_mean": float(g["tau"].mean()),
                "n": n,
                "vol": np.sqrt(m),
                "vol_lo": lo,
                "vol_hi": hi,
            }
        )
    table = pd.DataFrame(rows)
    res = {"table": table, "fit": None, "slope": None}
    if len(table) >= 2:
        # WLS of log vol on tau: Var(log vol_hat) ~ 1 / (2 n)
        x, y, w = table["tau_mean"], np.log(table["vol"]), 2 * table["n"]
        X = np.column_stack([np.ones(len(x)), x])
        XtW = X.T * w.to_numpy()
        cov = np.linalg.inv(XtW @ X)
        beta = cov @ XtW @ y.to_numpy()
        se = float(np.sqrt(cov[1, 1]))
        z = beta[1] / se
        res["slope"] = {
            "slope": float(beta[1]),
            "se": se,
            "z": float(z),
            "p_decline": float(stats.norm.cdf(z)),
            "front_back_ratio": float(table["vol"].iloc[0] / table["vol"].iloc[-1]),
        }
    if len(table) >= 3:
        sig = table["vol"] / np.sqrt(2 * table["n"])
        p0 = [table["vol"].iloc[0] * 1.2, table["vol"].iloc[-1] * 0.5, 1.0]
        try:
            p, pcov = optimize.curve_fit(
                _vol_curve,
                table["tau_mean"],
                table["vol"],
                p0=p0,
                sigma=sig,
                absolute_sigma=True,
                bounds=([0, 0, 0], [np.inf, np.inf, 100.0]),
                maxfev=20000,
            )
            perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
            res["fit"] = {
                "sigma_0": float(p[0]),
                "sigma_inf": float(p[1]),
                "kappa": float(p[2]),
                "se": dict(zip(("sigma_0", "sigma_inf", "kappa"), map(float, perr))),
                "half_life": float(np.log(2) / p[2]) if p[2] > 0 else np.inf,
            }
        except (RuntimeError, ValueError):
            res["fit"] = None
    return res


# ---------------------------------------------------------------------------
# Curve factors and spreads
# ---------------------------------------------------------------------------


def curve_pca(cm_prices: pd.DataFrame, n_components: int = 3, periods_per_year=252):
    """PCA of daily log changes of constant-maturity prices.

    Signs: PC1 loadings sum positive (level), PC2 rises with maturity (slope),
    PC3 positive in the middle (curvature).
    """
    d = np.log(cm_prices).diff().dropna()
    if len(d) < 3 or d.shape[1] < 2:
        raise ValueError("need >= 3 dates and >= 2 tenors without gaps")
    k = min(n_components, d.shape[1])
    X = d.to_numpy() - d.to_numpy().mean(axis=0)
    cov = X.T @ X / (len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    m = vecs.shape[0]
    for j in range(k):
        v = vecs[:, j]
        if j == 0:
            s = v.sum()
        elif j == 1:
            s = v[-1] - v[0]
        else:
            s = v[m // 2] - 0.5 * (v[0] + v[-1])
        if s < 0:
            vecs[:, j] = -v
    names = [f"PC{j + 1}" for j in range(k)]
    loadings = pd.DataFrame(vecs[:, :k], index=d.columns, columns=names)
    explained = pd.Series(vals[:k] / vals.sum(), index=names)
    scores = pd.DataFrame(X @ vecs[:, :k], index=d.index, columns=names)
    return {
        "loadings": loadings,
        "explained": explained,
        "scores": scores,
        "ann_vol": pd.Series(
            np.sqrt(np.clip(vals[:k], 0, None) * periods_per_year), index=names
        ),
    }


def spread_risk(
    cm_prices: pd.DataFrame,
    near,
    far,
    alpha: float = 0.05,
    periods_per_year: float = 252,
) -> dict:
    """Outright vs calendar spread vs min-variance hedge risk (daily log changes)."""
    d = np.log(cm_prices[[near, far]]).diff().dropna()
    if len(d) < 10:
        raise ValueError("need at least 10 daily changes")
    a, b = d[near].to_numpy(), d[far].to_numpy()
    h = float(np.cov(a, b)[0, 1] / np.var(b, ddof=1))
    series = {
        "outright_near": a,
        "outright_far": b,
        "spread_1to1": a - b,
        "hedged_min_var": a - h * b,
    }
    rows = []
    for name, x in series.items():
        loss = -x
        var = float(np.quantile(loss, 1 - alpha))
        tail = loss[loss >= var]
        rows.append(
            {
                "position": name,
                "ann_vol": float(x.std(ddof=1) * np.sqrt(periods_per_year)),
                "VaR": var,
                "ES": float(tail.mean()) if len(tail) else var,
            }
        )
    table = pd.DataFrame(rows).set_index("position")
    rho = float(np.corrcoef(a, b)[0, 1])
    return {
        "table": table,
        "hedge_ratio": h,
        "correlation": rho,
        "variance_reduction": 1 - float(np.var(a - h * b, ddof=1) / np.var(a, ddof=1)),
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# Schwartz one-factor model
# ---------------------------------------------------------------------------


def schwartz_log_futures(x, tau, kappa, alpha_star, sigma):
    """Schwartz (1997) one-factor log futures price given log spot ``x``."""
    x, tau = np.asarray(x, float), np.asarray(tau, float)
    e = np.exp(-kappa * tau)
    return e * x + (1 - e) * alpha_star + sigma**2 / (4 * kappa) * (1 - e**2)


def simulate_schwartz(
    start="2020-01-01",
    n_days: int = 504,
    s0: float = 60.0,
    kappa: float = 1.5,
    alpha: float | None = None,
    sigma: float = 0.35,
    lam: float = 0.0,
    n_contracts: int = 12,
    expiry_day: int = 20,
    periods_per_year: float = 252,
    seed=None,
) -> pd.DataFrame:
    """Simulate a long futures panel from the one-factor Schwartz model.

    Log spot ``X`` follows ``dX = kappa (alpha - X) dt + sigma dW`` with exact
    OU steps of ``1/periods_per_year`` on business days; futures are closed form
    with risk-neutral level ``alpha* = alpha - lam``.  Monthly contracts expire on
    ``expiry_day``; each date lists the next ``n_contracts`` expiries.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    x0 = np.log(s0)
    alpha = x0 if alpha is None else alpha
    dt = 1.0 / periods_per_year
    e = np.exp(-kappa * dt)
    sd = sigma * np.sqrt((1 - e**2) / (2 * kappa))
    x = np.empty(n_days)
    x[0] = x0
    for i in range(1, n_days):
        x[i] = alpha + (x[i - 1] - alpha) * e + sd * rng.standard_normal()
    first = pd.Timestamp(dates[0]).replace(day=1)
    months = pd.date_range(first, periods=n_contracts + n_days // 20 + 3, freq="MS")
    expiries = months + pd.Timedelta(days=expiry_day - 1)
    rows = []
    for d, xi in zip(dates, x):
        live = expiries[expiries > d][:n_contracts]
        tau = (live - d).days.to_numpy() / _YEAR
        lf = schwartz_log_futures(xi, tau, kappa, alpha - lam, sigma)
        for ex, p in zip(live, np.exp(lf)):
            rows.append((d, ex, p))
    out = pd.DataFrame(rows, columns=["date", "expiry", "price"])
    out.attrs["spot"] = pd.Series(np.exp(x), index=dates)
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    return ax


def _date_axis(ax):
    loc = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def term_structure_plot(panel: pd.DataFrame, dates=None, n: int = 4, ax=None):
    """Futures curves (price vs maturity) on a few dates."""
    ax = _ax(ax)
    df = _ensure(panel)
    all_dates = df["date"].drop_duplicates().sort_values().to_list()
    if dates is None:
        idx = np.unique(np.linspace(0, len(all_dates) - 1, n).round().astype(int))
        dates = [all_dates[i] for i in idx]
    cmap = plt.get_cmap("viridis")
    for i, d in enumerate(pd.to_datetime(list(dates))):
        g = df[df["date"] == d]
        if g.empty:
            continue
        ax.plot(
            g["tau"],
            g["price"],
            marker="o",
            ms=3,
            color=cmap(i / max(len(dates) - 1, 1)),
            label=d.strftime("%Y-%m-%d"),
        )
    ax.set_xlabel("maturity (years)")
    ax.set_ylabel("futures price")
    ax.set_title("Futures term structure")
    ax.legend(fontsize=8)
    return ax


def carry_plot(carry_df: pd.DataFrame, ax=None):
    """Annualised roll yield through time; green backwardation, red contango."""
    ax = _ax(ax)
    y = carry_df["roll_yield"]
    ax.plot(y.index, y, color="#1f4e79", lw=1.2)
    ax.fill_between(
        y.index, 0, y, where=y > 0, color="#27ae60", alpha=0.3, label="backwardation"
    )
    ax.fill_between(
        y.index, 0, y, where=y < 0, color="#c0392b", alpha=0.3, label="contango"
    )
    ax.axhline(0, color="0.3", lw=0.8)
    share = (carry_df["state"] == "backwardation").mean()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("roll yield (annualised)")
    ax.set_title(f"Carry: backwardated {share:.0%} of days")
    _date_axis(ax)
    ax.legend(fontsize=8)
    return ax


def decomposition_plot(rolled: pd.DataFrame, ax=None):
    """Cumulative rolled return split into curve move and roll-down."""
    ax = _ax(ax)
    for col, c, lab in (
        ("ret", "black", "rolled return"),
        ("curve_move", "#1f4e79", "curve move"),
        ("roll_down", "#e67e22", "roll-down"),
    ):
        ax.plot(rolled.index, rolled[col].cumsum(), color=c, lw=1.4, label=lab)
    rolls = rolled.index[rolled["rolled"].astype(bool)]
    for d in rolls:
        ax.axvline(d, color="0.85", lw=0.6, zorder=0)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("cumulative log return")
    ax.set_title("Where the futures return came from")
    _date_axis(ax)
    ax.legend(fontsize=8)
    return ax


def samuelson_plot(result: dict, ax=None):
    """Bucket vols with CIs and the fitted exponential decay."""
    ax = _ax(ax)
    t = result["table"]
    ax.errorbar(
        t["tau_mean"],
        t["vol"],
        yerr=[t["vol"] - t["vol_lo"], t["vol_hi"] - t["vol"]],
        fmt="o",
        color="#c0392b",
        capsize=3,
        label="realised vol",
    )
    fit = result.get("fit")
    if fit:
        x = np.linspace(0, t["tau_hi"].max(), 200)
        ax.plot(
            x,
            _vol_curve(x, fit["sigma_0"], fit["sigma_inf"], fit["kappa"]),
            color="#1f4e79",
            label=f"fit, half-life {fit['half_life']:.2f}y",
        )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("maturity (years)")
    ax.set_ylabel("annualised vol")
    ax.set_title("Samuelson effect")
    ax.legend(fontsize=8)
    return ax


def pca_plot(result: dict, ax=None):
    """Loadings of the curve principal components by tenor."""
    ax = _ax(ax)
    L = result["loadings"]
    for col in L.columns:
        ax.plot(
            L.index.astype(float),
            L[col],
            marker="o",
            label=f"{col} ({result['explained'][col]:.0%})",
        )
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlabel("tenor (years)")
    ax.set_ylabel("loading")
    ax.set_title("Curve factors")
    ax.legend(fontsize=8)
    return ax


def futures_dashboard(
    panel: pd.DataFrame,
    taus=(1 / 12, 0.25, 0.5, 0.75),
    roll_days: float = 5,
):
    """Term structure, carry, return decomposition, Samuelson and PCA panels."""
    df = _ensure(panel)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    term_structure_plot(df, ax=axes[0, 0])
    c = carry(df, min_days=roll_days)
    if len(c):
        carry_plot(c, ax=axes[0, 1])
    rr = rolled_returns(df, roll_days=roll_days)
    if len(rr):
        decomposition_plot(rr, ax=axes[0, 2])
    samuelson_plot(samuelson(df), ax=axes[1, 0])
    cm = constant_maturity(df, taus)
    pca = curve_pca(cm.dropna())
    pca_plot(pca, ax=axes[1, 1])
    ax = axes[1, 2]
    ax.axis("off")
    if len(rr):
        s = decomposition_summary(rr)
        lines = ["component   ann.mean   t(NW)"]
        for k, row in s.iterrows():
            lines.append(f"{k:<11} {row['ann_mean']:>8.2%} {row['t_stat']:>7.2f}")
        ax.text(0.02, 0.95, "\n".join(lines), family="monospace", va="top", fontsize=10)
    fig.tight_layout()
    return fig
