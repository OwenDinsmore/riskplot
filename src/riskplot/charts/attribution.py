"""Brinson performance attribution: allocation, selection and interaction.

Decomposes a portfolio's active return (portfolio minus benchmark) into the
part earned by over/under-weighting segments (*allocation*), the part earned by
picking better or worse holdings within segments (*selection*) and the cross
term (*interaction*).

Two single-period schemes are supported:

``"brinson_fachler"`` (default)
    allocation_i  = (wp_i - wb_i) * (rb_i - Rb)
    selection_i   = wb_i * (rp_i - rb_i)
    interaction_i = (wp_i - wb_i) * (rp_i - rb_i)

``"brinson_hood_beebower"``
    allocation_i  = (wp_i - wb_i) * rb_i      (selection/interaction as above)

Both sum exactly to ``Rp - Rb`` when each weight vector sums to one.  They
differ only per segment: Brinson-Fachler credits overweighting a segment only
if that segment beat the *total* benchmark, which is usually what readers
expect.

Multi-period effects are linked with the Carino (1999) logarithmic method so
that the linked effects add up to the *geometric* cumulative active return
``prod(1 + Rp_t) - prod(1 + Rb_t)``; adding single-period effects naively does
not.

Conventions for segments that appear on one side only:

* held by the portfolio but absent from the benchmark (and no benchmark return
  supplied for it): the segment's benchmark return is taken to be the total
  benchmark return, so its whole contribution
  ``wp_i * (rp_i - Rb)`` lands in interaction (or selection when
  ``interaction="selection"``) and its allocation effect is zero;
* in the benchmark but not held: the portfolio return is irrelevant (weight
  zero), so selection and interaction are zero and only allocation remains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "AttributionResult",
    "LinkedAttributionResult",
    "brinson_attribution",
    "linked_attribution",
    "carino_factor",
    "attribution_plot",
    "attribution_waterfall",
]

_METHODS = {
    "brinson_fachler": "brinson_fachler",
    "bf": "brinson_fachler",
    "brinson_hood_beebower": "brinson_hood_beebower",
    "bhb": "brinson_hood_beebower",
}
_EFFECTS = ["allocation", "selection", "interaction"]

ArrayLike = Mapping[str, float] | pd.Series


@dataclass
class AttributionResult:
    """Single-period Brinson attribution.

    ``table`` is indexed by segment with columns ``wp, wb, rp, rb,
    allocation, selection, interaction, total``.  When ``interaction`` was
    folded into selection the interaction column is all zeros.
    """

    table: pd.DataFrame
    portfolio_return: float
    benchmark_return: float
    method: str
    interaction_mode: str

    @property
    def active_return(self) -> float:
        return self.portfolio_return - self.benchmark_return

    @property
    def totals(self) -> pd.Series:
        """Summed allocation / selection / interaction / total effects."""
        return self.table[_EFFECTS + ["total"]].sum()

    def summary(self) -> pd.Series:
        out = self.totals.copy()
        out["portfolio_return"] = self.portfolio_return
        out["benchmark_return"] = self.benchmark_return
        out["active_return"] = self.active_return
        return out


@dataclass
class LinkedAttributionResult:
    """Multi-period attribution linked with the Carino method.

    ``periods`` holds one :class:`AttributionResult` per period (in order);
    ``table`` holds the linked per-segment effects; ``by_period`` the linked
    effect totals for each period.  ``table[effects].sum().sum()`` equals
    ``portfolio_return - benchmark_return`` (cumulative, geometric).
    """

    periods: dict = field(repr=False)
    table: pd.DataFrame
    by_period: pd.DataFrame
    portfolio_return: float
    benchmark_return: float
    method: str
    interaction_mode: str

    @property
    def active_return(self) -> float:
        return self.portfolio_return - self.benchmark_return

    @property
    def totals(self) -> pd.Series:
        return self.table[_EFFECTS + ["total"]].sum()

    def summary(self) -> pd.Series:
        out = self.totals.copy()
        out["portfolio_return"] = self.portfolio_return
        out["benchmark_return"] = self.benchmark_return
        out["active_return"] = self.active_return
        out["arithmetic_sum_of_periods"] = sum(
            r.active_return for r in self.periods.values()
        )
        return out


def _as_series(values: ArrayLike, name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        s = values.astype(float)
    elif isinstance(values, Mapping):
        s = pd.Series({k: float(v) for k, v in values.items()}, dtype=float)
    else:
        raise TypeError(f"{name} must be a mapping or pandas Series keyed by segment")
    if s.index.has_duplicates:
        dups = sorted(map(str, s.index[s.index.duplicated()].unique()))
        raise ValueError(f"{name} has duplicate segments: {dups}")
    if not np.isfinite(s.to_numpy()).all():
        bad = list(s.index[~np.isfinite(s.to_numpy())])
        raise ValueError(f"{name} has non-finite values for segments {bad}")
    return s


def _check_weights(w: pd.Series, name: str, normalize: bool, tol: float) -> pd.Series:
    if (w < 0).any() and normalize:
        raise ValueError(f"{name}: cannot normalize weights with short positions")
    total = float(w.sum())
    if normalize:
        if total <= 0:
            raise ValueError(f"{name} must have a positive sum to normalize")
        return w / total
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"{name} sum to {total:.6g}, not 1; pass normalize=True or add a "
            "cash segment"
        )
    return w


def brinson_attribution(
    portfolio_weights: ArrayLike,
    benchmark_weights: ArrayLike,
    portfolio_returns: ArrayLike,
    benchmark_returns: ArrayLike,
    method: str = "brinson_fachler",
    interaction: str = "separate",
    normalize: bool = False,
    tol: float = 1e-6,
) -> AttributionResult:
    """Single-period Brinson attribution of active return.

    Parameters
    ----------
    portfolio_weights, benchmark_weights
        Segment weights (mapping or Series keyed by segment).  Each must sum
        to one (within ``tol``) unless ``normalize=True``.  Segments missing
        from one side get weight zero there.
    portfolio_returns, benchmark_returns
        Segment returns for the period (decimal, e.g. 0.02 for 2%).  A
        return is required for every segment with non-zero weight on that
        side; returns for zero-weight segments are optional.
    method
        ``"brinson_fachler"`` / ``"bf"`` or ``"brinson_hood_beebower"`` /
        ``"bhb"``.
    interaction
        ``"separate"`` keeps the interaction term; ``"selection"`` folds it
        into selection (selection_i = wp_i * (rp_i - rb_i)).
    """
    key = _METHODS.get(str(method).lower())
    if key is None:
        raise ValueError(f"unknown method {method!r}; use one of {sorted(_METHODS)}")
    if interaction not in ("separate", "selection"):
        raise ValueError("interaction must be 'separate' or 'selection'")

    wp = _as_series(portfolio_weights, "portfolio_weights")
    wb = _as_series(benchmark_weights, "benchmark_weights")
    rp = _as_series(portfolio_returns, "portfolio_returns")
    rb = _as_series(benchmark_returns, "benchmark_returns")

    segments = list(dict.fromkeys(list(wb.index) + list(wp.index)))
    wp = _check_weights(
        wp.reindex(segments, fill_value=0.0), "portfolio_weights", normalize, tol
    )
    wb = _check_weights(
        wb.reindex(segments, fill_value=0.0), "benchmark_weights", normalize, tol
    )

    missing_rp = [s for s in segments if wp[s] != 0 and s not in rp.index]
    missing_rb = [s for s in segments if wb[s] != 0 and s not in rb.index]
    if missing_rp:
        raise ValueError(f"portfolio_returns missing for held segments {missing_rp}")
    if missing_rb:
        raise ValueError(
            f"benchmark_returns missing for benchmark segments {missing_rb}"
        )

    rb_seg = rb.reindex(segments)
    Rb = float((wb * rb_seg.fillna(0.0)).sum())
    # Segments outside the benchmark are measured against the total benchmark.
    rb_seg = rb_seg.where(wb != 0, rb_seg.fillna(Rb))
    rb_seg = rb_seg.fillna(Rb)
    rp_seg = rp.reindex(segments)
    # Unheld segments: portfolio return is irrelevant; use rb so terms vanish.
    rp_seg = rp_seg.where(wp != 0, rb_seg)
    Rp = float((wp * rp_seg).sum())

    dw = wp - wb
    if key == "brinson_fachler":
        allocation = dw * (rb_seg - Rb)
    else:
        allocation = dw * rb_seg
    if interaction == "separate":
        selection = wb * (rp_seg - rb_seg)
        inter = dw * (rp_seg - rb_seg)
    else:
        selection = wp * (rp_seg - rb_seg)
        inter = pd.Series(0.0, index=segments)

    table = pd.DataFrame(
        {
            "wp": wp,
            "wb": wb,
            "rp": rp_seg,
            "rb": rb_seg,
            "allocation": allocation,
            "selection": selection,
            "interaction": inter,
        },
        index=pd.Index(segments, name="segment"),
    )
    table["total"] = table[_EFFECTS].sum(axis=1)
    return AttributionResult(
        table=table,
        portfolio_return=Rp,
        benchmark_return=Rb,
        method=key,
        interaction_mode=interaction,
    )


def carino_factor(portfolio_return: float, benchmark_return: float) -> float:
    """Carino log-linking coefficient ``(ln(1+Rp) - ln(1+Rb)) / (Rp - Rb)``.

    Falls back to its limit ``1 / (1 + R)`` when the two returns coincide.
    """
    rp, rb = float(portfolio_return), float(benchmark_return)
    if rp <= -1 or rb <= -1:
        raise ValueError("returns must be greater than -100% for log linking")
    if np.isclose(rp, rb, rtol=0.0, atol=1e-12):
        return 1.0 / (1.0 + rp)
    return (np.log1p(rp) - np.log1p(rb)) / (rp - rb)


def linked_attribution(
    data: pd.DataFrame,
    period_col: str = "period",
    segment_col: str = "segment",
    columns: Mapping[str, str] | None = None,
    method: str = "brinson_fachler",
    interaction: str = "separate",
    normalize: bool = False,
    tol: float = 1e-6,
) -> LinkedAttributionResult:
    """Multi-period Brinson attribution linked with the Carino method.

    Parameters
    ----------
    data
        Long-format frame with one row per (period, segment) and columns for
        portfolio weight, benchmark weight, portfolio return and benchmark
        return.  By default these are ``wp, wb, rp, rb``; rename via
        ``columns={"wp": "port_wt", ...}``.  Missing values are treated as a
        segment absent from that side in that period.
    period_col, segment_col
        Column names for the period and segment keys.  Periods are processed
        in sorted order.
    """
    cols = {"wp": "wp", "wb": "wb", "rp": "rp", "rb": "rb"}
    if columns:
        unknown = set(columns) - set(cols)
        if unknown:
            raise ValueError(f"unknown column keys {sorted(unknown)}; use wp/wb/rp/rb")
        cols.update(columns)
    need = [period_col, segment_col] + list(cols.values())
    missing = [c for c in need if c not in data.columns]
    if missing:
        raise ValueError(f"data is missing columns {missing}")
    if data.empty:
        raise ValueError("data is empty")
    if data.duplicated([period_col, segment_col]).any():
        raise ValueError("data has duplicate (period, segment) rows")

    periods = {}
    for period, g in data.sort_values(period_col).groupby(period_col, sort=True):
        g = g.set_index(segment_col)
        periods[period] = brinson_attribution(
            g[cols["wp"]].fillna(0.0),
            g[cols["wb"]].fillna(0.0),
            g[cols["rp"]].dropna(),
            g[cols["rb"]].dropna(),
            method=method,
            interaction=interaction,
            normalize=normalize,
            tol=tol,
        )

    Rp = float(np.prod([1 + r.portfolio_return for r in periods.values()]) - 1)
    Rb = float(np.prod([1 + r.benchmark_return for r in periods.values()]) - 1)
    k = carino_factor(Rp, Rb)

    linked_tables = []
    rows = {}
    for period, res in periods.items():
        scale = carino_factor(res.portfolio_return, res.benchmark_return) / k
        t = res.table[_EFFECTS] * scale
        linked_tables.append(t)
        rows[period] = {
            **t.sum().to_dict(),
            "total": float(t.to_numpy().sum()),
            "portfolio_return": res.portfolio_return,
            "benchmark_return": res.benchmark_return,
            "scale": scale,
        }
    table = pd.concat(linked_tables).groupby(level=0, sort=False).sum()
    table.index.name = "segment"
    table["total"] = table[_EFFECTS].sum(axis=1)
    by_period = pd.DataFrame.from_dict(rows, orient="index")
    by_period.index.name = period_col
    return LinkedAttributionResult(
        periods=periods,
        table=table,
        by_period=by_period,
        portfolio_return=Rp,
        benchmark_return=Rb,
        method=periods[next(iter(periods))].method,
        interaction_mode=interaction,
    )


_COLORS = {
    "allocation": "#4C72B0",
    "selection": "#DD8452",
    "interaction": "#8C8C8C",
}


def attribution_plot(
    result: AttributionResult | LinkedAttributionResult,
    ax: plt.Axes | None = None,
    effects: Sequence[str] = ("allocation", "selection", "interaction"),
    sort: bool = True,
    as_bps: bool = True,
    figsize: tuple = (9, 6),
    title: str | None = None,
):
    """Horizontal grouped bars of each effect per segment, with a total marker."""
    bad = [e for e in effects if e not in _EFFECTS]
    if bad:
        raise ValueError(f"unknown effects {bad}; choose from {_EFFECTS}")
    effects = [
        e
        for e in effects
        if not (e == "interaction" and result.interaction_mode == "selection")
    ]
    if not effects:
        raise ValueError("no effects to plot")
    scale = 1e4 if as_bps else 100.0
    unit = "bps" if as_bps else "%"
    table = result.table.copy()
    if sort:
        table = table.sort_values("total")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    y = np.arange(len(table))
    h = 0.8 / len(effects)
    for i, eff in enumerate(effects):
        ax.barh(
            y - 0.4 + h * (i + 0.5),
            table[eff] * scale,
            height=h,
            color=_COLORS[eff],
            label=eff.capitalize(),
        )
    ax.scatter(
        table["total"] * scale, y, marker="D", color="black", zorder=3, label="Total"
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([str(s) for s in table.index])
    ax.set_xlabel(f"Contribution to active return ({unit})")
    if title is None:
        title = (
            f"Brinson attribution ({result.method.replace('_', '-').title()}): "
            f"active {result.active_return * scale:+.1f} {unit}"
        )
    ax.set_title(title)
    ax.legend(loc="best", fontsize="small")
    ax.grid(axis="x", alpha=0.3)
    return fig, ax


def attribution_waterfall(
    result: AttributionResult | LinkedAttributionResult,
    ax: plt.Axes | None = None,
    as_pct: bool = True,
    figsize: tuple = (8, 5),
    title: str | None = None,
):
    """Waterfall from benchmark return through the effects to portfolio return."""
    scale = 100.0 if as_pct else 1.0
    totals = result.totals
    steps = [
        e
        for e in _EFFECTS
        if not (e == "interaction" and result.interaction_mode == "selection")
    ]
    labels = ["Benchmark"] + [s.capitalize() for s in steps] + ["Portfolio"]
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    level = result.benchmark_return * scale
    ax.bar(0, level, color="#4682B4")
    ax.annotate(
        f"{level:.2f}", (0, level), ha="center", va="bottom" if level >= 0 else "top"
    )
    for i, eff in enumerate(steps, start=1):
        v = float(totals[eff]) * scale
        ax.bar(i, v, bottom=level, color="#2E8B57" if v >= 0 else "#DC143C")
        ax.annotate(
            f"{v:+.2f}", (i, level + v), ha="center", va="bottom" if v >= 0 else "top"
        )
        ax.plot([i - 1 + 0.4, i - 0.4], [level, level], color="#808080", linewidth=0.8)
        level += v
    end = result.portfolio_return * scale
    n = len(labels) - 1
    ax.plot([n - 1 + 0.4, n - 0.4], [level, level], color="#808080", linewidth=0.8)
    ax.bar(n, end, color="#4682B4")
    ax.annotate(f"{end:.2f}", (n, end), ha="center", va="bottom" if end >= 0 else "top")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Return (%)" if as_pct else "Return")
    ax.set_title(title or "Benchmark to portfolio return")
    return fig, ax
