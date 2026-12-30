"""Sequence-of-returns risk: how long a portfolio lasts when you spend from it.

A portfolio that pays out a fixed amount each period is exposed to the *order*
of returns, not just their average: losses early on, while the balance is
large, sell more units at low prices and are never recovered.  Two retirees
with exactly the same set of annual returns can end with very different
outcomes.  This module measures that risk on historical start-date cohorts,
on block-bootstrapped paths and in closed form.

All returns are per withdrawal period (usually annual) and should be *real*
(inflation-adjusted) so that a "fixed" withdrawal keeps its purchasing power;
:func:`to_real` converts nominal returns.  Withdrawals are taken at the start
of each period: ``W[t+1] = (W[t] - w[t]) * (1 + r[t])``.

Spending rules (all decide ``w[t]`` from information at ``t`` only)
    :func:`fixed_real` - the "4% rule": ``rate * W0`` every period.
    :func:`percent_of_portfolio` - ``rate * W[t]``; never depletes, spending
    absorbs all the risk.
    :func:`guardrails` - Guyton-Klinger style: keep last period's withdrawal
    unless the current withdrawal rate drifts outside
    ``rate * (1 +/- band)``; then cut or raise it by ``adjust``.
    :func:`floor_ceiling` - ``rate * W[t]`` clipped to
    ``[floor, ceiling] * rate * W0``.

Analysis
    :func:`run_withdrawals` - simulate a rule on one or many paths: wealth,
    planned and paid spending, shortfalls and the depletion period.
    :func:`max_sustainable_rate` - exact largest fixed real withdrawal rate a
    path supports over its horizon, ``1 / sum_t prod_{s<t} 1 / (1 + r_s)``
    (Bengen's SAFEMAX for a historical cohort).
    :func:`historical_cohorts` - every full start-date window of a history:
    sustainable rate, rule outcome and the first-decade return that drives it.
    :func:`success_curve` - moving-block bootstrap success probability by
    withdrawal rate with Wilson CIs, and the safe withdrawal rate at each
    confidence level (quantile of the per-path sustainable rate).
    :func:`sequence_risk` - the same returns in their original, reversed,
    worst-first and best-first order plus random permutations: without
    withdrawals the ending wealth is identical, with them it is not.  Also the
    wealth-at-risk profile showing which periods' returns matter most.
    :func:`compare_rules` - success, spending level, spending volatility and
    worst cut for several rules on common paths.
    :func:`ruin_probability` - closed-form perpetual-withdrawal ruin
    probability under geometric Brownian motion (Dufresne / Milevsky):
    ``P = GammaCDF(2 c / (sigma^2 W0); shape = 2 mu / sigma^2 - 1)``.

Plots
    :func:`cohort_plot`, :func:`success_curve_plot`, :func:`wealth_fan_plot`,
    :func:`sequence_plot`, :func:`withdrawal_dashboard`.

References: Bengen (1994), "Determining withdrawal rates using historical
data"; Guyton and Klinger (2006); Milevsky and Robinson (2000); Dufresne
(1990) on perpetuities; Kunsch (1989) on the moving-block bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "Rule",
    "fixed_real",
    "percent_of_portfolio",
    "guardrails",
    "floor_ceiling",
    "to_real",
    "run_withdrawals",
    "max_sustainable_rate",
    "historical_cohorts",
    "cohort_summary",
    "bootstrap_paths",
    "success_curve",
    "sequence_risk",
    "compare_rules",
    "ruin_probability",
    "cohort_plot",
    "success_curve_plot",
    "wealth_fan_plot",
    "sequence_plot",
    "withdrawal_dashboard",
]

_KINDS = ("fixed", "percent", "guardrails", "floor_ceiling")


# --------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rule:
    """A spending rule; build with the helper constructors."""

    kind: str
    rate: float
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"unknown rule kind {self.kind!r}")
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("rate must be a non-negative number")

    @property
    def label(self) -> str:
        extra = ", ".join(f"{k}={v:g}" for k, v in self.params.items())
        base = f"{self.kind} {self.rate:.2%}"
        return f"{base} ({extra})" if extra else base


def fixed_real(rate: float) -> Rule:
    """Withdraw ``rate * W0`` every period (constant real spending)."""
    return Rule("fixed", float(rate))


def percent_of_portfolio(rate: float) -> Rule:
    """Withdraw ``rate * W[t]``; spending moves one-for-one with wealth."""
    if rate >= 1:
        raise ValueError("percent-of-portfolio rate must be below 1")
    return Rule("percent", float(rate))


def guardrails(rate: float, band: float = 0.2, adjust: float = 0.1) -> Rule:
    """Guyton-Klinger style guardrails around an initial ``rate``.

    Each period the previous planned withdrawal is kept unless the current
    withdrawal rate ``w / W`` is above ``rate * (1 + band)`` (cut by
    ``adjust``) or below ``rate * (1 - band)`` (raise by ``adjust``).
    """
    if not 0 < band < 1 or not 0 < adjust < 1:
        raise ValueError("band and adjust must be in (0, 1)")
    return Rule("guardrails", float(rate), {"band": band, "adjust": adjust})


def floor_ceiling(rate: float, floor: float = 0.85, ceiling: float = 1.5) -> Rule:
    """``rate * W[t]`` clipped to ``[floor, ceiling] * rate * W0``."""
    if not 0 <= floor <= 1 <= ceiling:
        raise ValueError("need 0 <= floor <= 1 <= ceiling")
    return Rule("floor_ceiling", float(rate), {"floor": floor, "ceiling": ceiling})


def _rule(rule) -> Rule:
    if isinstance(rule, Rule):
        return rule
    if isinstance(rule, (int, float, np.floating)):
        return fixed_real(float(rule))
    raise TypeError("rule must be a Rule or a fixed withdrawal rate")


# ---------------------------------------------------------------- inputs
def to_real(returns, inflation) -> pd.Series:
    """Real returns ``(1 + r) / (1 + inflation) - 1`` (aligned on the index)."""
    r = pd.Series(returns, dtype=float)
    pi = pd.Series(inflation, dtype=float)
    if not isinstance(returns, pd.Series):
        pi.index = r.index
    r, pi = r.align(pi, join="inner")
    if (pi <= -1).any():
        raise ValueError("inflation must be above -100%")
    return (1 + r) / (1 + pi) - 1


def _paths(returns) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("returns must be a 1-D path or a (paths, periods) array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contain NaN or inf")
    if np.any(arr <= -1):
        raise ValueError("returns must be above -100%")
    return arr


# ------------------------------------------------------------- simulation
def run_withdrawals(returns, rule=0.04, initial: float = 1.0) -> dict:
    """Simulate a spending rule on one path or a ``(paths, periods)`` array.

    Returns a dict of arrays (``paths x periods``): ``wealth`` (``T + 1``
    columns, start of period before spending), ``planned`` and ``paid``
    withdrawals and ``shortfall``; plus per path ``depleted`` (a planned
    withdrawal could not be paid in full), ``depletion_period`` (first such
    period, ``-1`` if never), ``terminal`` wealth and ``total_paid``.
    """
    rule = _rule(rule)
    gross = 1 + _paths(returns)
    if initial <= 0:
        raise ValueError("initial wealth must be positive")
    n, T = gross.shape
    c = rule.rate * initial
    wealth = np.empty((n, T + 1))
    planned = np.empty((n, T))
    paid = np.empty((n, T))
    W = np.full(n, float(initial))
    prev = np.full(n, c)
    for t in range(T):
        wealth[:, t] = W
        if rule.kind == "fixed":
            w = np.full(n, c)
        elif rule.kind == "percent":
            w = rule.rate * W
        elif rule.kind == "floor_ceiling":
            p = rule.params
            w = np.clip(rule.rate * W, p["floor"] * c, p["ceiling"] * c)
        else:  # guardrails
            p = rule.params
            if t == 0:
                w = prev.copy()
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    cur = np.where(W > 0, prev / W, np.inf)
                w = np.where(
                    cur > rule.rate * (1 + p["band"]),
                    prev * (1 - p["adjust"]),
                    np.where(
                        cur < rule.rate * (1 - p["band"]),
                        prev * (1 + p["adjust"]),
                        prev,
                    ),
                )
        prev = w
        planned[:, t] = w
        pay = np.minimum(w, np.maximum(W, 0.0))
        paid[:, t] = pay
        W = (W - pay) * gross[:, t]
    wealth[:, T] = W
    shortfall = planned - paid
    tol = 1e-12 * initial
    short = shortfall > tol
    depleted = short.any(axis=1)
    first = np.where(depleted, short.argmax(axis=1), -1)
    return {
        "rule": rule,
        "wealth": wealth,
        "planned": planned,
        "paid": paid,
        "shortfall": shortfall,
        "depleted": depleted,
        "depletion_period": first,
        "terminal": W,
        "total_paid": paid.sum(axis=1),
    }


def max_sustainable_rate(returns) -> np.ndarray | float:
    """Largest fixed real withdrawal rate each path supports over its horizon.

    With start-of-period withdrawals ``c`` the ending wealth is
    ``W0 G(0,T) - c sum_t G(t,T)``; setting it to zero gives
    ``c / W0 = 1 / sum_{t=0}^{T-1} 1 / G(0,t)`` with ``G(0,0) = 1``.  Any rate
    up to this value pays every withdrawal; anything above runs out.
    """
    gross = 1 + _paths(returns)
    growth = np.cumprod(gross, axis=1)
    disc = np.concatenate([np.ones((gross.shape[0], 1)), 1 / growth[:, :-1]], axis=1)
    out = 1 / disc.sum(axis=1)
    return float(out[0]) if np.ndim(returns) == 1 else out


def _annualised(r: np.ndarray) -> float:
    return float(np.exp(np.mean(np.log1p(r))) - 1)


def historical_cohorts(
    returns, horizon: int = 30, rule=0.04, initial: float = 1.0, lead: int = 10
) -> pd.DataFrame:
    """One row per full ``horizon``-period start-date window of a history.

    Columns: sustainable rate (``safemax``), whether ``rule`` survived, the
    depletion period, ending and minimum paid spending relative to the initial
    plan, and the annualised return of the first and last ``lead`` periods
    and of the whole window - the first decade explains most of the spread.
    """
    r = pd.Series(returns, dtype=float).dropna()
    if horizon < 1 or horizon > len(r):
        raise ValueError("horizon must be between 1 and the history length")
    rule = _rule(rule)
    lead = max(1, min(lead, horizon))
    rows = []
    vals = r.to_numpy()
    for i in range(len(r) - horizon + 1):
        win = vals[i : i + horizon]
        sim = run_withdrawals(win, rule, initial)
        plan0 = rule.rate * initial
        rows.append(
            {
                "start": r.index[i],
                "safemax": max_sustainable_rate(win),
                "success": not bool(sim["depleted"][0]),
                "depletion_period": int(sim["depletion_period"][0]),
                "terminal": float(sim["terminal"][0]),
                "min_spend_ratio": (
                    float(sim["paid"][0].min() / plan0) if plan0 > 0 else np.nan
                ),
                "first_return": _annualised(win[:lead]),
                "last_return": _annualised(win[-lead:]),
                "window_return": _annualised(win),
            }
        )
    return pd.DataFrame(rows).set_index("start")


def _rank_corr(a, b) -> float:
    a, b = pd.Series(a), pd.Series(b)
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(a.rank().corr(b.rank()))


def cohort_summary(cohorts: pd.DataFrame) -> pd.Series:
    """Share of cohorts surviving, SAFEMAX range and the sequence effect.

    ``corr_first`` / ``corr_last`` are rank correlations of SAFEMAX with the
    first- and last-``lead`` returns; ``corr_first >> corr_last`` is the
    sequence-of-returns effect.
    """
    return pd.Series(
        {
            "cohorts": len(cohorts),
            "success_rate": cohorts["success"].mean(),
            "safemax_min": cohorts["safemax"].min(),
            "safemax_median": cohorts["safemax"].median(),
            "worst_start": cohorts["safemax"].idxmin(),
            "corr_first": _rank_corr(cohorts["safemax"], cohorts["first_return"]),
            "corr_last": _rank_corr(cohorts["safemax"], cohorts["last_return"]),
            "corr_window": _rank_corr(cohorts["safemax"], cohorts["window_return"]),
        }
    )


# --------------------------------------------------------------- bootstrap
def bootstrap_paths(
    returns, horizon: int, n_paths: int = 2000, block: int = 1, seed=None
) -> np.ndarray:
    """Moving-block bootstrap paths ``(n_paths, horizon)`` from a history."""
    r = np.asarray(pd.Series(returns, dtype=float).dropna(), dtype=float)
    n = len(r)
    if n < 2:
        raise ValueError("need at least two returns")
    if horizon < 1 or n_paths < 1:
        raise ValueError("horizon and n_paths must be positive")
    block = int(max(1, min(block, n)))
    rng = np.random.default_rng(seed)
    nb = -(-horizon // block)
    starts = rng.integers(0, n - block + 1, size=(n_paths, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_paths, -1)[:, :horizon]
    return r[idx]


def _wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return mid - half, mid + half


def success_curve(
    returns,
    rates=None,
    horizon: int = 30,
    n_paths: int = 2000,
    block: int = 1,
    confidence=(0.9, 0.95),
    seed=None,
    paths=None,
) -> dict:
    """Bootstrap success probability of a fixed real withdrawal by rate.

    Every rate is evaluated on the same paths, so the curve is monotone.  A
    path succeeds at rate ``x`` exactly when ``x <= max_sustainable_rate``, so
    the safe withdrawal rate at confidence ``q`` is the ``1 - q`` quantile of
    the per-path sustainable rate.  Pass ``paths`` to reuse simulated paths.

    Returns ``{"table": DataFrame, "swr": Series, "safemax": array}``.
    """
    if paths is None:
        paths = bootstrap_paths(returns, horizon, n_paths, block, seed)
    paths = _paths(paths)
    smax = max_sustainable_rate(paths)
    smax = np.atleast_1d(smax)
    if rates is None:
        hi = float(np.quantile(smax, 0.9))
        rates = np.round(np.linspace(0.01, max(0.02, hi * 1.1), 25), 4)
    rates = np.asarray(rates, dtype=float)
    n = len(smax)
    k = (smax[None, :] >= rates[:, None]).sum(axis=1)
    lo, hi = _wilson(k, n)
    table = pd.DataFrame(
        {"success": k / n, "ci_low": lo, "ci_high": hi, "n_paths": n},
        index=pd.Index(rates, name="rate"),
    )
    swr = pd.Series(
        {q: float(np.quantile(smax, 1 - q)) for q in confidence}, name="swr"
    )
    swr.index.name = "confidence"
    return {"table": table, "swr": swr, "safemax": smax}


# ---------------------------------------------------------- sequence risk
def sequence_risk(
    returns, rate: float = 0.04, n_perm: int = 2000, seed=None, initial=1.0
) -> dict:
    """How much the *order* of one return path matters for a fixed withdrawal.

    ``orders`` compares the original order with reversed, worst-first
    (ascending, the least favourable arrangement) and best-first; with no
    withdrawals all four end at the same wealth.  ``permutations`` gives the
    distribution of SAFEMAX over random reorderings and the percentile of the
    original order.  ``wealth_at_risk`` is the average share of the path's
    invested wealth exposed in each period (after spending) under the fixed
    rate - early periods carry more money, so their returns matter more.
    """
    r = np.asarray(pd.Series(returns, dtype=float).dropna(), dtype=float)
    _paths(r)
    orders = {
        "original": r,
        "reversed": r[::-1],
        "worst_first": np.sort(r),
        "best_first": np.sort(r)[::-1],
    }
    rows = {}
    for name, path in orders.items():
        sim = run_withdrawals(path, fixed_real(rate), initial)
        rows[name] = {
            "safemax": max_sustainable_rate(path),
            "terminal": float(sim["terminal"][0]),
            "depleted": bool(sim["depleted"][0]),
            "depletion_period": int(sim["depletion_period"][0]),
            "terminal_no_withdrawal": float(initial * np.prod(1 + path)),
        }
    table = pd.DataFrame(rows).T
    rng = np.random.default_rng(seed)
    perm = (
        np.array([rng.permutation(r) for _ in range(int(n_perm))])
        if n_perm
        else r[None]
    )
    smax = np.atleast_1d(max_sustainable_rate(perm))
    sim_o = run_withdrawals(r, fixed_real(rate), initial)
    invested = sim_o["wealth"][0, :-1] - sim_o["paid"][0]
    war = invested / invested.sum() if invested.sum() > 0 else invested * np.nan
    return {
        "orders": table,
        "perm_safemax": smax,
        "original_percentile": float((smax < rows["original"]["safemax"]).mean()),
        "perm_success": float((smax >= rate).mean()),
        "wealth_at_risk": pd.Series(war, name="wealth_at_risk"),
        "paths": orders,
        "rate": rate,
    }


# ----------------------------------------------------------- rule compare
def compare_rules(
    returns, rules, initial: float = 1.0, horizon=None, **boot
) -> pd.DataFrame:
    """Outcome table for several spending rules on common paths.

    ``returns`` is either a ``(paths, periods)`` array or a history, in which
    case ``horizon`` and bootstrap keywords (``n_paths``, ``block``, ``seed``)
    build the paths.  Spending is measured relative to each rule's initial
    planned withdrawal; ``spend_vol`` is the median per-path volatility of
    log changes in *planned* spending (how much the rule itself moves
    spending), while ``min_spend`` uses paid spending (depletion shows up).
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim == 1 and horizon is not None:
        arr = bootstrap_paths(arr, horizon, **boot)
    paths = _paths(arr)
    out = {}
    for rule in rules:
        rule = _rule(rule)
        sim = run_withdrawals(paths, rule, initial)
        plan0 = rule.rate * initial
        rel = sim["paid"] / plan0 if plan0 > 0 else sim["paid"] * np.nan
        changes = np.diff(np.log(np.maximum(sim["planned"], 1e-300)), axis=1)
        out[rule.label] = {
            "success": 1 - sim["depleted"].mean(),
            "median_terminal": float(np.median(sim["terminal"])),
            "p10_terminal": float(np.quantile(sim["terminal"], 0.1)),
            "mean_spend": float(rel.mean()),
            "p10_spend": float(np.quantile(rel, 0.1)),
            "min_spend": float(np.median(rel.min(axis=1))),
            "spend_vol": float(np.median(changes.std(axis=1))) if changes.size else 0.0,
            "total_paid": float(np.mean(sim["total_paid"])),
        }
    return pd.DataFrame(out).T


# ------------------------------------------------------------ closed form
def ruin_probability(rate, mu: float, sigma: float, initial: float = 1.0):
    """Perpetual-withdrawal ruin probability under GBM (continuous spending).

    Wealth follows ``dW = (mu W - c) dt + sigma W dB`` with ``c = rate *
    initial`` per unit time; ``mu`` is the arithmetic (real) drift.  The
    present value of spending forever is ``2 c / (sigma^2 Gamma(nu))`` with
    ``nu = 2 mu / sigma^2 - 1`` (Dufresne), so
    ``P(ruin) = GammaCDF(2 c / (sigma^2 W0); nu)``, and 1 when ``nu <= 0``.
    """
    if sigma <= 0 or initial <= 0:
        raise ValueError("sigma and initial must be positive")
    x = 2 * np.asarray(rate, dtype=float) / sigma**2  # 2 c / (sigma^2 W0)
    nu = 2 * mu / sigma**2 - 1
    if nu <= 0:
        p = np.ones_like(x)
    else:
        p = stats.gamma.cdf(x, nu)
    p = np.where(np.asarray(rate) <= 0, 0.0, p)
    return float(p) if np.ndim(p) == 0 else p


# -------------------------------------------------------------------- plots
def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    return ax


def cohort_plot(cohorts: pd.DataFrame, rate: float | None = None, ax=None):
    """SAFEMAX by start date, coloured by first-decade return."""
    ax = _ax(ax)
    x = np.arange(len(cohorts))
    sc = ax.scatter(
        x, cohorts["safemax"], c=cohorts["first_return"], cmap="RdYlGn", s=18
    )
    ax.plot(x, cohorts["safemax"], color="0.6", lw=0.8, zorder=0)
    if rate is not None:
        ax.axhline(rate, color="k", ls="--", lw=1, label=f"rule {rate:.1%}")
        ax.legend(loc="upper right")
    step = max(1, len(x) // 8)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([str(i)[:10] for i in cohorts.index[::step]], rotation=30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.set_ylabel("max sustainable rate")
    ax.set_title("Sustainable withdrawal rate by start date")
    plt.colorbar(sc, ax=ax, label="first-period annualised return")
    return ax


def success_curve_plot(result: dict, ax=None):
    """Success probability vs withdrawal rate with Wilson band and SWRs."""
    ax = _ax(ax)
    t = result["table"]
    ax.plot(t.index, t["success"], color="C0", label="P(success)")
    ax.fill_between(t.index, t["ci_low"], t["ci_high"], color="C0", alpha=0.2)
    for q, v in result["swr"].items():
        ax.axvline(v, ls=":", color="C3", lw=1)
        ax.annotate(
            f"SWR {q:.0%}: {v:.2%}", (v, q), xytext=(4, 0), textcoords="offset points"
        )
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.set_xlabel("initial withdrawal rate")
    ax.set_ylabel("probability of never running out")
    ax.set_ylim(0, 1.02)
    ax.set_title("Withdrawal success curve (bootstrap)")
    return ax


def wealth_fan_plot(paths, rule=0.04, initial=1.0, quantiles=(0.1, 0.5, 0.9), ax=None):
    """Quantile bands of wealth over time and the share of paths depleted."""
    ax = _ax(ax)
    sim = run_withdrawals(paths, rule, initial)
    W = sim["wealth"]
    t = np.arange(W.shape[1])
    qs = np.quantile(W, quantiles, axis=0)
    ax.fill_between(t, qs[0], qs[-1], alpha=0.25, color="C0", label="10-90%")
    ax.plot(t, qs[len(quantiles) // 2], color="C0", label="median")
    ax.axhline(0, color="k", lw=0.8)
    ax2 = ax.twinx()
    dep = np.array([(W[:, i] <= 0).mean() for i in t])
    ax2.plot(t, dep, color="C3", ls="--", label="share depleted")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("share depleted")
    ax.set_xlabel("period")
    ax.set_ylabel("wealth")
    ax.set_title(f"Wealth paths: {_rule(rule).label}")
    ax.legend(loc="upper left")
    return ax


def sequence_plot(result: dict, initial=1.0, ax=None):
    """Wealth under the original, reversed, worst- and best-first orders."""
    ax = _ax(ax)
    for name, path in result["paths"].items():
        sim = run_withdrawals(path, fixed_real(result["rate"]), initial)
        ax.plot(sim["wealth"][0], label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("period")
    ax.set_ylabel("wealth")
    ax.set_title(f"Same returns, different order ({result['rate']:.1%} withdrawals)")
    ax.legend()
    return ax


def withdrawal_dashboard(
    returns, rate: float = 0.04, horizon: int = 30, n_paths: int = 2000, block=1, seed=0
):
    """Cohorts, success curve, wealth fan and sequence comparison."""
    r = pd.Series(returns, dtype=float).dropna()
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2)
    if len(r) >= horizon:
        cohort_plot(
            historical_cohorts(r, horizon, rate), rate, ax=fig.add_subplot(gs[0, 0])
        )
    paths = bootstrap_paths(r, horizon, n_paths, block, seed)
    success_curve_plot(success_curve(r, paths=paths), ax=fig.add_subplot(gs[0, 1]))
    wealth_fan_plot(paths, fixed_real(rate), ax=fig.add_subplot(gs[1, 0]))
    sequence_plot(
        sequence_risk(r.iloc[:horizon], rate, n_perm=0), ax=fig.add_subplot(gs[1, 1])
    )
    fig.tight_layout()
    return fig
