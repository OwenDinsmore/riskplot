"""Rebalancing policy risk: drift, turnover, costs and tracking error.

A multi-asset portfolio with a target mix drifts as assets earn different
returns.  Rebalancing back to target controls that drift (and the tracking
error against the constant-mix benchmark) but costs turnover.  This module
backtests rebalancing rules point in time, compares them on risk, cost and
tracking error, decomposes the rebalancing (diversification) return, and
shows the band-width trade-off.

Mechanics (per period ``t``)
    Start-of-period weights ``w`` earn the asset returns ``r_t``; the
    portfolio earns ``w . r_t`` and the weights drift to
    ``w' = w (1 + r_t) / (1 + w . r_t)``.  At the end of the period the
    policy looks only at ``w'`` and the calendar (no look-ahead) and may trade
    to ``w' + k (target - w')`` (``k`` = ``fraction``; 1 = full rebalance).
    Traded value is ``sum |dw|`` of portfolio value (two-way turnover); a
    proportional cost of ``cost_bps`` per unit traded is taken from wealth.
    The initial allocation to target is free.

Policies (:class:`Policy`)
    ``Policy("none")`` buy-and-hold; ``Policy("periodic", every=k)`` every
    ``k`` periods (``k=1`` is the constant-mix benchmark);
    ``Policy("calendar", freq="QE")`` on the last observation of each
    calendar period of a DatetimeIndex; ``Policy("band", band=0.05)`` when any
    weight is more than ``band`` from target (``relative=True`` measures
    ``|w'/target - 1|``).  ``band`` also combines with ``periodic`` /
    ``calendar`` (check the band only on calendar dates).

Functions
    :func:`backtest_rebalancing` - one policy: wealth, weights, trades,
    turnover, costs, drift and tracking error vs constant mix.
    :func:`compare_policies` - scorecard across policies.
    :func:`band_frontier` - turnover / cost vs tracking error over band widths.
    :func:`diversification_return` - constant-mix log growth minus the
    weighted average of the assets' log growth (the rebalancing return), next
    to the variance approximation ``(sum w_i s_i^2 - s_p^2) / 2``.
    :func:`policy_bootstrap` - moving-block bootstrap of the annualised growth
    difference between each policy and a reference policy, re-running every
    policy on each resampled path.

Plots
    :func:`weight_drift_plot`, :func:`policy_comparison_plot`,
    :func:`band_frontier_plot`, :func:`rebalancing_dashboard`.

References: Perold and Sharpe (1988), "Dynamic strategies for asset
allocation"; Booth and Fama (1992), "Diversification returns and asset
contributions"; Willenbrock (2011), "Diversification return, portfolio
rebalancing, and the commodity return puzzle"; Kunsch (1989).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "Policy",
    "RebalanceResult",
    "backtest_rebalancing",
    "compare_policies",
    "band_frontier",
    "diversification_return",
    "policy_bootstrap",
    "weight_drift_plot",
    "policy_comparison_plot",
    "band_frontier_plot",
    "rebalancing_dashboard",
]

_KINDS = ("none", "periodic", "calendar", "band")


@dataclass(frozen=True)
class Policy:
    """A rebalancing rule.

    Parameters
    ----------
    kind:
        ``"none"``, ``"periodic"``, ``"calendar"`` or ``"band"``.
    every:
        Period count for ``"periodic"``.
    freq:
        pandas offset alias for ``"calendar"`` (``"ME"``, ``"QE"``, ``"YE"``,
        ...); rebalancing happens on the last observation of each period.
    band:
        Drift tolerance.  Required for ``"band"``; optional filter for
        ``"periodic"`` / ``"calendar"``.
    relative:
        Measure drift as ``|w / target - 1|`` instead of ``|w - target|``.
    fraction:
        Share of the gap to target closed by each trade, in ``(0, 1]``.
    name:
        Label used in tables and plots (auto-generated if empty).
    """

    kind: str = "none"
    every: int | None = None
    freq: str | None = None
    band: float | None = None
    relative: bool = False
    fraction: float = 1.0
    name: str = ""

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")
        if self.kind == "periodic" and (self.every is None or self.every < 1):
            raise ValueError("periodic policy needs every >= 1")
        if self.kind == "calendar" and not self.freq:
            raise ValueError("calendar policy needs freq")
        if self.kind == "band" and self.band is None:
            raise ValueError("band policy needs band")
        if self.band is not None and self.band < 0:
            raise ValueError("band must be >= 0")
        if not 0 < self.fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if self.kind == "none":
            s = "buy-and-hold"
        elif self.kind == "periodic":
            s = "constant mix" if self.every == 1 else f"every {self.every}"
        elif self.kind == "calendar":
            s = f"calendar {self.freq}"
        else:
            s = ""
        if self.band is not None:
            b = f"{'rel ' if self.relative else ''}band {self.band:g}"
            s = f"{s} + {b}" if s else b
        if self.fraction < 1:
            s += f" (k={self.fraction:g})"
        return s


@dataclass
class RebalanceResult:
    """Output of :func:`backtest_rebalancing`."""

    policy: Policy
    wealth: pd.Series
    weights: pd.DataFrame  # end-of-period weights after any trade
    drifted: pd.DataFrame  # end-of-period weights before any trade
    turnover: pd.Series  # two-way traded value / wealth per period
    costs: pd.Series  # cost as fraction of wealth per period
    returns: pd.Series  # net portfolio return per period
    benchmark_returns: pd.Series  # costless constant-mix returns
    summary: dict


def _prep(returns, target):
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a DataFrame (rows = periods)")
    if returns.shape[0] < 2 or returns.shape[1] < 2:
        raise ValueError("need at least 2 periods and 2 assets")
    r = returns.astype(float)
    if r.isna().any().any():
        raise ValueError("returns contain NaN")
    if (r <= -1).any().any():
        raise ValueError("returns must be > -1")
    if isinstance(target, pd.Series):
        t = target.reindex(r.columns)
        if t.isna().any():
            raise ValueError("target is missing some return columns")
        t = t.to_numpy(float)
    else:
        t = np.asarray(target, float)
    if t.shape != (r.shape[1],):
        raise ValueError("target length must equal number of assets")
    if (t < 0).any() or not math.isclose(t.sum(), 1.0, abs_tol=1e-9):
        raise ValueError("target must be long-only and sum to 1")
    return r, t


def _calendar_flags(index, n, policy):
    flags = np.zeros(n, bool)
    if policy.kind == "periodic":
        flags[policy.every - 1 :: policy.every] = True
    elif policy.kind == "calendar":
        if not isinstance(index, pd.DatetimeIndex):
            raise TypeError("calendar policy needs a DatetimeIndex")
        per = index.to_period(_period_alias(policy.freq))
        last = np.r_[per[1:] != per[:-1], True]
        # the final row only closes a period if it is a genuine period end;
        # we do not know that, so never trade on the very last observation.
        last[-1] = False
        flags = np.asarray(last, bool)
    elif policy.kind == "band":
        flags[:] = True
    return flags


def _period_alias(freq):
    f = freq.upper()
    for suffix in ("E", "S"):
        if len(f) > 1 and f.endswith(suffix):
            f = f[:-1]
    return {"M": "M", "Q": "Q", "Y": "Y", "A": "Y", "W": "W", "D": "D"}.get(f, f)


def backtest_rebalancing(
    returns: pd.DataFrame,
    target,
    policy: Policy | None = None,
    cost_bps: float = 0.0,
    periods_per_year: int = 252,
) -> RebalanceResult:
    """Backtest one rebalancing policy point in time.

    Parameters
    ----------
    returns:
        Simple asset returns, one row per period, one column per asset.
    target:
        Target weights (array or Series keyed by column), long-only, sum 1.
    policy:
        :class:`Policy` (default buy-and-hold).
    cost_bps:
        Proportional cost per unit of two-way traded value, in basis points.
    periods_per_year:
        Annualisation factor.
    """
    policy = policy or Policy("none")
    r, t = _prep(returns, target)
    if cost_bps < 0:
        raise ValueError("cost_bps must be >= 0")
    R = r.to_numpy()
    n, m = R.shape
    flags = _calendar_flags(r.index, n, policy)
    c = cost_bps / 1e4

    w = t.copy()
    W = np.empty((n, m))
    D = np.empty((n, m))
    turn = np.zeros(n)
    cost = np.zeros(n)
    net = np.empty(n)
    for i in range(n):
        gross = 1.0 + w @ R[i]
        drift = w * (1.0 + R[i]) / gross
        D[i] = drift
        new = drift
        if flags[i]:
            trade = True
            if policy.band is not None:
                if policy.relative:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dev = np.where(t > 0, np.abs(drift / t - 1.0), 0.0)
                else:
                    dev = np.abs(drift - t)
                trade = bool(np.max(dev) > policy.band + 1e-15)
            if trade:
                new = drift + policy.fraction * (t - drift)
                turn[i] = float(np.abs(new - drift).sum())
                cost[i] = c * turn[i]
        net[i] = gross * (1.0 - cost[i]) - 1.0
        W[i] = new
        w = new

    idx = r.index
    cols = r.columns
    wealth = pd.Series(np.cumprod(1.0 + net), index=idx, name=policy.label)
    bench = pd.Series(R @ t, index=idx, name="constant mix")
    res = RebalanceResult(
        policy=policy,
        wealth=wealth,
        weights=pd.DataFrame(W, index=idx, columns=cols),
        drifted=pd.DataFrame(D, index=idx, columns=cols),
        turnover=pd.Series(turn, index=idx, name="turnover"),
        costs=pd.Series(cost, index=idx, name="cost"),
        returns=pd.Series(net, index=idx, name=policy.label),
        benchmark_returns=bench,
        summary={},
    )
    res.summary = _summarise(res, t, periods_per_year)
    return res


def _max_drawdown(wealth):
    w = np.r_[1.0, np.asarray(wealth, float)]
    peak = np.maximum.accumulate(w)
    return float(np.max(1.0 - w / peak))


def _summarise(res, t, ppy):
    net = res.returns.to_numpy()
    n = len(net)
    years = n / ppy
    logg = np.log1p(net)
    ann_growth = math.expm1(logg.mean() * ppy)
    vol = float(net.std(ddof=1) * math.sqrt(ppy))
    active = net - res.benchmark_returns.to_numpy()
    te = float(active.std(ddof=1) * math.sqrt(ppy))
    drift = np.abs(res.drifted.to_numpy() - t).max(axis=1)
    trades = int((res.turnover.to_numpy() > 0).sum())
    return {
        "policy": res.policy.label,
        "ann_growth": ann_growth,
        "ann_vol": vol,
        "max_drawdown": _max_drawdown(res.wealth),
        "terminal_wealth": float(res.wealth.iloc[-1]),
        "rebalances": trades,
        "rebalances_per_year": trades / years,
        "turnover_per_year": float(res.turnover.sum() / years),
        "cost_per_year": float(res.costs.sum() / years),
        "tracking_error": te,
        "mean_drift": float(drift.mean()),
        "max_drift": float(drift.max()),
    }


def compare_policies(
    returns: pd.DataFrame,
    target,
    policies=None,
    cost_bps: float = 0.0,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Scorecard of several policies (one row each, indexed by label)."""
    if policies is None:
        policies = _default_policies(returns)
    rows = [
        backtest_rebalancing(returns, target, p, cost_bps, periods_per_year).summary
        for p in policies
    ]
    out = pd.DataFrame(rows).set_index("policy")
    if out.index.duplicated().any():
        raise ValueError("policy labels must be unique (set Policy.name)")
    return out


def _default_policies(returns):
    ps = [Policy("none"), Policy("periodic", every=1)]
    if isinstance(returns.index, pd.DatetimeIndex):
        ps += [Policy("calendar", freq="ME"), Policy("calendar", freq="QE")]
    else:
        ps += [Policy("periodic", every=21), Policy("periodic", every=63)]
    ps += [Policy("band", band=0.05), Policy("band", band=0.20, relative=True)]
    return ps


def band_frontier(
    returns: pd.DataFrame,
    target,
    bands=None,
    relative: bool = False,
    fraction: float = 1.0,
    cost_bps: float = 0.0,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Turnover, cost and tracking error for a grid of band widths."""
    if bands is None:
        bands = np.array([0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20])
    rows = []
    for b in bands:
        p = Policy("band", band=float(b), relative=relative, fraction=fraction)
        s = backtest_rebalancing(returns, target, p, cost_bps, periods_per_year)
        rows.append({"band": float(b), **{k: v for k, v in s.summary.items()}})
    return pd.DataFrame(rows).drop(columns="policy").set_index("band")


def diversification_return(
    returns: pd.DataFrame, target, periods_per_year: int = 252
) -> dict:
    """Rebalancing (diversification) return of the constant-mix portfolio.

    Returns annualised log-growth quantities:

    ``constant_mix`` - mean log growth of the continuously rebalanced mix;
    ``weighted_assets`` - ``sum w_i`` x each asset's mean log growth;
    ``diversification_return`` - their difference;
    ``approximation`` - ``(sum w_i s_i^2 - s_p^2) / 2`` from sample variances
    of simple returns (Booth-Fama / Willenbrock);
    ``buy_and_hold`` - annualised log growth of the never-rebalanced
    portfolio over the sample, and ``rebalancing_vs_hold`` the gap to it.
    """
    r, t = _prep(returns, target)
    R = r.to_numpy()
    n = R.shape[0]
    lg = np.log1p(R).mean(axis=0) * periods_per_year
    rp = R @ t
    cm = float(np.log1p(rp).mean() * periods_per_year)
    wa = float(t @ lg)
    var_i = R.var(axis=0, ddof=1) * periods_per_year
    var_p = float(rp.var(ddof=1) * periods_per_year)
    bh_w = float(t @ np.prod(1.0 + R, axis=0))
    bh = math.log(bh_w) / n * periods_per_year
    return {
        "constant_mix": cm,
        "weighted_assets": wa,
        "diversification_return": cm - wa,
        "approximation": 0.5 * (float(t @ var_i) - var_p),
        "buy_and_hold": bh,
        "rebalancing_vs_hold": cm - bh,
    }


def _block_indices(n, block, rng):
    k = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=k)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def policy_bootstrap(
    returns: pd.DataFrame,
    target,
    policies=None,
    reference: int = 0,
    cost_bps: float = 0.0,
    n_boot: int = 200,
    block: int = 21,
    ci: float = 0.90,
    periods_per_year: int = 252,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Block-bootstrap the annualised log-growth gap of each policy.

    Each replicate resamples whole rows in moving blocks (keeping the
    original index, so calendar rules still apply) and re-runs every policy
    on the same path.  ``reference`` is the position of the policy that the
    others are compared with.  Reported per policy: sample gap, bootstrap
    mean, CI and the share of replicates with a positive gap.
    """
    if policies is None:
        policies = _default_policies(returns)
    policies = list(policies)
    r, t = _prep(returns, target)
    n = len(r)
    if not 1 <= block <= n:
        raise ValueError("block must be between 1 and len(returns)")
    if not 0 <= reference < len(policies):
        raise ValueError("reference out of range")
    rng = np.random.default_rng(seed)

    def gaps(frame):
        g = []
        for p in policies:
            net = backtest_rebalancing(frame, t, p, cost_bps, periods_per_year).returns
            g.append(np.log1p(net.to_numpy()).mean() * periods_per_year)
        g = np.asarray(g)
        return g - g[reference]

    base = gaps(r)
    boots = np.empty((n_boot, len(policies)))
    vals = r.to_numpy()
    for b in range(n_boot):
        ix = _block_indices(n, block, rng)
        frame = pd.DataFrame(vals[ix], index=r.index, columns=r.columns)
        boots[b] = gaps(frame)
    a = (1 - ci) / 2
    labels = [p.label for p in policies]
    return pd.DataFrame(
        {
            "gap": base,
            "boot_mean": boots.mean(axis=0),
            "ci_low": np.quantile(boots, a, axis=0),
            "ci_high": np.quantile(boots, 1 - a, axis=0),
            "p_positive": (boots > 0).mean(axis=0),
        },
        index=pd.Index(labels, name="policy"),
    )


# ------------------------------------------------------------------ plots
def weight_drift_plot(result: RebalanceResult, target=None, ax=None):
    """Drifted weights over time, target lines and rebalance markers."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    d = result.drifted
    for j, col in enumerate(d.columns):
        line = ax.plot(d.index, d[col], lw=1.2, label=str(col))[0]
        if target is not None:
            tv = target[col] if isinstance(target, pd.Series) else np.asarray(target)[j]
            ax.axhline(tv, color=line.get_color(), ls="--", lw=0.8, alpha=0.7)
    trades = result.turnover[result.turnover > 0].index
    for x in trades:
        ax.axvline(x, color="0.6", lw=0.5, alpha=0.4)
    ax.set_title(f"Weight drift - {result.policy.label} ({len(trades)} rebalances)")
    ax.set_ylabel("weight before trade")
    ax.legend(loc="upper left", fontsize=8, ncol=min(len(d.columns), 4))
    return ax


def policy_comparison_plot(table: pd.DataFrame, axes=None):
    """Bars of growth, tracking error and turnover per policy."""
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = list(table.index)
    y = np.arange(len(labels))
    specs = [
        ("ann_growth", "annualised growth", 100, "%"),
        ("tracking_error", "tracking error vs constant mix", 100, "%"),
        ("turnover_per_year", "turnover / year", 100, "%"),
    ]
    for ax, (col, title, scale, unit) in zip(axes, specs):
        ax.barh(y, table[col] * scale, color="#4c72b0")
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [])
        ax.set_title(title)
        ax.set_xlabel(unit)
        ax.invert_yaxis()
    return axes


def band_frontier_plot(frontier: pd.DataFrame, ax=None):
    """Tracking error vs turnover along band widths (labels = band)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    x = frontier["turnover_per_year"] * 100
    yv = frontier["tracking_error"] * 100
    ax.plot(x, yv, "o-", color="#c44e52")
    for b, xi, yi in zip(frontier.index, x, yv):
        ax.annotate(f"{b:g}", (xi, yi), textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("turnover / year (%)")
    ax.set_ylabel("tracking error vs constant mix (%)")
    ax.set_title("Band width trade-off")
    return ax


def rebalancing_dashboard(
    returns: pd.DataFrame,
    target,
    policies=None,
    cost_bps: float = 0.0,
    periods_per_year: int = 252,
):
    """Wealth paths, drift under the first band policy, scorecard, frontier."""
    if policies is None:
        policies = _default_policies(returns)
    policies = list(policies)
    results = [
        backtest_rebalancing(returns, target, p, cost_bps, periods_per_year)
        for p in policies
    ]
    table = pd.DataFrame([r.summary for r in results]).set_index("policy")
    front = band_frontier(
        returns, target, cost_bps=cost_bps, periods_per_year=periods_per_year
    )
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2)
    ax0 = fig.add_subplot(gs[0, 0])
    for r in results:
        ax0.plot(r.wealth.index, r.wealth, lw=1, label=r.policy.label)
    ax0.set_title("Wealth (net of costs)")
    ax0.legend(fontsize=7)
    band = next((r for r in results if r.policy.band is not None), results[0])
    weight_drift_plot(band, target, ax=fig.add_subplot(gs[0, 1]))
    ax2 = fig.add_subplot(gs[1, 0])
    y = np.arange(len(table))
    ax2.barh(y, table["tracking_error"] * 100, color="#4c72b0")
    ax2.set_yticks(y)
    ax2.set_yticklabels(table.index, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("tracking error vs constant mix (%)")
    ax2.set_title("Tracking error by policy")
    band_frontier_plot(front, ax=fig.add_subplot(gs[1, 1]))
    fig.tight_layout()
    return fig
