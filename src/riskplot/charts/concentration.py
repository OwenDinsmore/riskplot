"""Concentration risk: how much of a book rides on a few names?

A portfolio, loan book or counterparty list can look diversified by count and
still depend on a handful of exposures. This module measures that, using the
standard measures from credit-portfolio and competition analysis:

* :func:`concentration_metrics` computes the Herfindahl–Hirschman index
  ``HHI = sum(s_i^2)`` over exposure shares ``s_i``, its normalised form
  ``(HHI - 1/n) / (1 - 1/n)``, the **effective number of names** ``1 / HHI``
  (the count of equal exposures with the same HHI), the Gini coefficient, the
  entropy-based effective number ``exp(-sum s_i ln s_i)``, and top-k shares.
* :func:`lorenz_curve` gives the cumulative share of exposure held by the
  smallest ``p`` share of names.
* :func:`concentration_by_group` splits concentration by sector, region or rating.
  It reports each group's share, its own effective number of names, and its
  contribution to the name-level HHI. It also gives the HHI across groups.
* :func:`concentration_history` computes the metrics for each date of a
  dates × names exposure panel.
* Three plotters: :func:`lorenz_plot`, :func:`pareto_chart` (sorted exposure
  bars with the cumulative share and the number of names needed to reach a
  threshold), and :func:`concentration_history_plot`.

Exposures are non-negative amounts (notional, EAD, market value). Signed
positions are taken in absolute value by default (``absolute=True``), so a
short counts as exposure. Missing values are dropped and non-finite values are
rejected.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "concentration_metrics",
    "lorenz_curve",
    "concentration_by_group",
    "concentration_history",
    "lorenz_plot",
    "pareto_chart",
    "concentration_history_plot",
]


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def _raw_series(exposures: Any) -> pd.Series:
    """Exposures as a float Series (names from a Series index or mapping keys)."""
    if isinstance(exposures, pd.DataFrame):
        raise TypeError("pass a single exposure column (Series), not a DataFrame")
    if isinstance(exposures, pd.Series):
        return exposures.astype(float)
    if isinstance(exposures, Mapping):
        return pd.Series(dict(exposures), dtype=float)
    return pd.Series(np.asarray(exposures, dtype=float).reshape(-1))


def _exposures(exposures: Any, absolute: bool = True) -> pd.Series:
    """Coerce exposures to a float Series of non-negative values, NaN dropped."""
    s = _raw_series(exposures).dropna()
    if np.isinf(s.to_numpy()).any():
        raise ValueError("exposures contain infinite values")
    if absolute:
        s = s.abs()
    elif (s < 0).any():
        raise ValueError(
            f"{int((s < 0).sum())} negative exposure(s); pass absolute=True to use |exposure|"
        )
    if s.empty:
        raise ValueError("no exposures (all missing)")
    if float(s.sum()) <= 0:
        raise ValueError("total exposure is zero")
    return s


def _shares(s: pd.Series) -> np.ndarray:
    v = s.to_numpy(dtype=float)
    return v / v.sum()


def _gini(values: np.ndarray) -> float:
    """Gini coefficient of non-negative values (0 = equal, -> 1 = one holds all)."""
    x = np.sort(values)
    n = x.size
    if n < 2:
        return 0.0
    total = x.sum()
    i = np.arange(1, n + 1)
    return float((2.0 * np.sum(i * x)) / (n * total) - (n + 1.0) / n)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def concentration_metrics(
    exposures: Any,
    *,
    top: Sequence[int] = (1, 5, 10),
    absolute: bool = True,
) -> pd.Series:
    """Summary concentration statistics for one set of exposures.

    Parameters
    ----------
    exposures : Series, mapping or array-like
        Exposure per name. A Series index (or mapping keys) names the
        exposures; otherwise positions are used.
    top : sequence of int, default (1, 5, 10)
        Report the combined share of the ``k`` largest names for each ``k``.
    absolute : bool, default True
        Use ``|exposure|``. If False, negative exposures raise ``ValueError``.

    Returns
    -------
    pandas.Series
        ``n``, ``total``, ``hhi``, ``hhi_normalized``, ``effective_n``,
        ``entropy_n``, ``gini``, ``largest`` (name of the largest exposure),
        ``largest_share``, and ``top_<k>_share`` for each ``k``.
        ``hhi_normalized`` is 0 for equal exposures and 1 when one name holds
        everything (NaN for a single name).
    """
    s = _exposures(exposures, absolute)
    shares = _shares(s)
    n = shares.size
    hhi = float(np.sum(shares**2))
    nz = shares[shares > 0]
    entropy = float(-np.sum(nz * np.log(nz)))
    out: dict[str, Any] = {
        "n": n,
        "total": float(s.sum()),
        "hhi": hhi,
        "hhi_normalized": (hhi - 1.0 / n) / (1.0 - 1.0 / n) if n > 1 else math.nan,
        "effective_n": 1.0 / hhi,
        "entropy_n": math.exp(entropy),
        "gini": _gini(shares),
        "largest": s.idxmax(),
        "largest_share": float(shares.max()),
    }
    ordered = np.sort(shares)[::-1]
    for k in top:
        k = int(k)
        if k < 1:
            raise ValueError(f"top values must be >= 1, got {k}")
        out[f"top_{k}_share"] = float(ordered[:k].sum())
    return pd.Series(out, dtype=object)


def lorenz_curve(exposures: Any, *, absolute: bool = True) -> pd.DataFrame:
    """Lorenz curve: share of exposure held by the smallest share of names.

    Returns
    -------
    pandas.DataFrame
        Columns ``name_share`` and ``exposure_share``, starting at (0, 0) and
        ending at (1, 1), with names sorted from smallest to largest. The area
        between the curve and the diagonal, times two, is the Gini coefficient.
    """
    s = _exposures(exposures, absolute)
    x = np.sort(_shares(s))
    n = x.size
    return pd.DataFrame(
        {
            "name_share": np.concatenate([[0.0], np.arange(1, n + 1) / n]),
            "exposure_share": np.concatenate([[0.0], np.cumsum(x)]),
        }
    )


def concentration_by_group(
    exposures: Any,
    groups: Any,
    *,
    absolute: bool = True,
) -> pd.DataFrame:
    """Concentration within and across groups (sector, region, rating, ...).

    Parameters
    ----------
    exposures : Series, mapping or array-like
        Exposure per name.
    groups : Series, mapping or array-like
        Group label per name. A Series/mapping is aligned to the exposures by
        name; an array must be positionally aligned to them.

    Returns
    -------
    pandas.DataFrame
        One row per group, sorted by exposure (largest first): ``exposure``,
        ``share`` of the total, ``n`` names, ``effective_n`` within the group,
        ``largest_share`` within the group, and ``hhi_contribution``, the
        group's share of the name-level HHI (sums to 1). In ``attrs``:
        ``group_hhi`` (HHI of the group shares), ``group_effective_n`` and
        ``name_hhi``.
    """
    raw = _raw_series(exposures)
    s = _exposures(raw, absolute)
    if isinstance(groups, (pd.Series, Mapping)):
        g = pd.Series(dict(groups)) if isinstance(groups, Mapping) else groups
        missing = s.index.difference(g.index)
        if len(missing):
            raise ValueError(
                f"{len(missing)} exposure name(s) have no group, e.g. {missing[0]!r}"
            )
        g = g[~g.index.duplicated()].reindex(s.index)
    else:
        arr = np.asarray(groups, dtype=object).reshape(-1)
        if arr.size != len(raw):
            raise ValueError(f"groups has {arr.size} labels for {len(raw)} exposures")
        g = pd.Series(arr, index=raw.index).reindex(s.index)
    g = g.fillna("(none)").astype(str)

    values = s.to_numpy(dtype=float)
    labels = g.to_numpy()
    total = float(values.sum())
    shares = values / total
    name_hhi = float(np.sum(shares**2))
    rows = []
    for label in pd.unique(labels):
        mask = labels == label
        part = values[mask]
        part_total = float(part.sum())
        if part_total > 0:
            within = part / part_total
            eff_n = 1.0 / float(np.sum(within**2))
            largest = float(within.max())
        else:
            eff_n = largest = math.nan
        rows.append(
            {
                "group": label,
                "exposure": part_total,
                "share": part_total / total,
                "n": int(mask.sum()),
                "effective_n": eff_n,
                "largest_share": largest,
                "hhi_contribution": float(np.sum(shares[mask] ** 2) / name_hhi),
            }
        )
    out = pd.DataFrame(rows).sort_values("exposure", ascending=False, kind="mergesort")
    out = out.set_index("group")
    group_hhi = float((out["share"] ** 2).sum())
    out.attrs.update(
        group_hhi=group_hhi, group_effective_n=1.0 / group_hhi, name_hhi=name_hhi
    )
    return out


def concentration_history(
    panel: pd.DataFrame,
    *,
    top: Sequence[int] = (1, 5, 10),
    absolute: bool = True,
) -> pd.DataFrame:
    """Concentration metrics for each row of a dates × names exposure panel.

    Missing cells mean the name is not in the book on that date. Dates where
    every exposure is missing or zero are skipped.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``panel`` (minus skipped dates), with the numeric columns
        of :func:`concentration_metrics`.
    """
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel must be a DataFrame (rows = dates, columns = names)")
    records = {}
    for date, row in panel.iterrows():
        vals = row.dropna().astype(float)
        if vals.empty or float(vals.abs().sum() if absolute else vals.sum()) <= 0:
            continue
        m = concentration_metrics(vals, top=top, absolute=absolute)
        records[date] = m.drop(labels=["largest"])
    if not records:
        raise ValueError("no date has a positive total exposure")
    out = pd.DataFrame.from_dict(records, orient="index").astype(float)
    out["n"] = out["n"].astype(int)
    out.index.name = panel.index.name
    return out


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def _axes(ax: Any, figsize: tuple[float, float] = (7, 5)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def lorenz_plot(
    exposures: Any,
    *,
    label: str | None = None,
    ax: Any = None,
    absolute: bool = True,
    color: str | None = None,
):
    """Plot the Lorenz curve of exposures against perfect equality.

    Call it repeatedly on the same ``ax`` to compare books or dates. The
    equality diagonal is drawn only once.

    Returns
    -------
    matplotlib.axes.Axes
        ``ax.concentration`` holds the :func:`concentration_metrics` Series of
        the last curve drawn.
    """
    ax = _axes(ax, (6, 6))
    curve = lorenz_curve(exposures, absolute=absolute)
    m = concentration_metrics(exposures, absolute=absolute)
    if not getattr(ax, "_riskplot_lorenz_diag", False):
        ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=1, label="equal exposures")
        ax._riskplot_lorenz_diag = True
    name = (
        label if label is not None else getattr(exposures, "name", None) or "exposures"
    )
    ax.plot(
        curve["name_share"],
        curve["exposure_share"],
        lw=2,
        color=color,
        label=f"{name} (Gini {m['gini']:.2f}, eff. N {m['effective_n']:.1f})",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Share of names (smallest first)")
    ax.set_ylabel("Share of exposure")
    ax.set_title("Lorenz curve of exposures")
    ax.legend(loc="upper left", fontsize="small")
    ax.concentration = m
    return ax


def pareto_chart(
    exposures: Any,
    *,
    top: int = 20,
    threshold: float = 0.8,
    ax: Any = None,
    absolute: bool = True,
    color: str = "#3b6ea8",
    line_color: str = "#c0392b",
):
    """Largest exposures as bars, with the cumulative share on a second axis.

    The ``top`` largest names are drawn as bars (shares of the total). If there
    are more names, the rest are pooled into an "others" bar. The cumulative
    share line is marked where it first reaches ``threshold``. The title gives
    the HHI, the effective number of names, and how many names make up
    ``threshold`` of the book.

    Returns
    -------
    matplotlib.axes.Axes
        The bar axes. ``ax.concentration`` holds the metrics,
        ``ax.names_to_threshold`` the number of names needed to reach
        ``threshold``, and ``ax.cumulative_ax`` the twin axes.
    """
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    if top < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    s = _exposures(exposures, absolute)
    m = concentration_metrics(s, absolute=absolute)
    shares = (s / s.sum()).sort_values(ascending=False, kind="mergesort")
    cum_all = shares.cumsum().to_numpy()
    # Smallest k with cumulative share >= threshold (tolerate float round-off).
    names_needed = int(np.searchsorted(cum_all, threshold - 1e-12) + 1)
    names_needed = min(names_needed, shares.size)

    shown = shares.iloc[:top]
    labels = [str(i) for i in shown.index]
    values = list(shown.to_numpy())
    rest = float(shares.iloc[top:].sum())
    n_rest = max(0, shares.size - top)
    if n_rest:
        labels.append(f"others ({n_rest})")
        values.append(rest)

    ax = _axes(ax, (max(7, 0.4 * len(values) + 3), 5))
    x = np.arange(len(values))
    bars = ax.bar(x, values, color=color)
    if n_rest:
        bars[-1].set_color("0.7")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize="small")
    ax.set_ylabel("Share of total exposure")
    ax.set_ylim(0, max(values) * 1.15)

    ax2 = ax.twinx()
    cum_shown = np.cumsum(values)
    ax2.plot(x, cum_shown, color=line_color, marker="o", ms=3, lw=1.5)
    ax2.axhline(threshold, color=line_color, ls=":", lw=1)
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("Cumulative share")
    if names_needed <= top:
        ax2.axvline(names_needed - 1, color=line_color, ls=":", lw=1)
        ax2.annotate(
            f"{names_needed} name{'s' if names_needed != 1 else ''} = {threshold:.0%}",
            (names_needed - 1, threshold),
            xytext=(5, -14),
            textcoords="offset points",
            color=line_color,
            fontsize="small",
        )
    ax.set_title(
        f"Exposure concentration: HHI {m['hhi']:.3f}, effective N {m['effective_n']:.1f} "
        f"of {m['n']}\n{names_needed} largest names = {threshold:.0%} of exposure"
    )
    ax.concentration = m
    ax.names_to_threshold = names_needed
    ax.cumulative_ax = ax2
    return ax


def concentration_history_plot(
    panel: pd.DataFrame,
    *,
    top: Sequence[int] = (1, 5, 10),
    ax: Any = None,
    absolute: bool = True,
):
    """Effective number of names (left axis) and top-k shares (right axis) over time.

    Returns
    -------
    matplotlib.axes.Axes
        The left axes. ``ax.history`` holds the :func:`concentration_history`
        frame and ``ax.share_ax`` the twin axes.
    """
    hist = concentration_history(panel, top=top, absolute=absolute)
    ax = _axes(ax, (9, 5))
    ax.plot(
        hist.index,
        hist["effective_n"],
        color="black",
        lw=2,
        label="effective N (1/HHI)",
    )
    ax.plot(hist.index, hist["n"], color="0.6", lw=1, ls="--", label="names held")
    ax.set_ylabel("Number of names")
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    for k in top:
        ax2.plot(
            hist.index, hist[f"top_{int(k)}_share"], lw=1.5, label=f"top {int(k)} share"
        )
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Share of exposure")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize="small")
    ax.set_title("Concentration over time")
    ax.history = hist
    ax.share_ax = ax2
    return ax
