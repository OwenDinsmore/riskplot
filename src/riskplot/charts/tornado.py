"""One-way sensitivity analysis: tornado charts and spider plots.

A tornado chart ranks model inputs by how much the model output moves when
each input is swung from a low to a high value while every other input is held
at its base case.  A spider plot shows the full response curve of the output to
each input across that range, which exposes non-linear and non-monotonic
responses that the two end points of a tornado bar can hide.

Three entry points:

* :func:`one_way_sensitivity` evaluates a Python callable at the base case and
  at each input's low/high value (optionally on a grid) and returns a tidy
  table sorted by swing.
* :func:`tornado_chart` draws that table (or any table/mapping of low/high
  outputs you computed elsewhere, e.g. in a spreadsheet model).
* :func:`spider_plot` draws output-versus-input curves for the same model.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["one_way_sensitivity", "tornado_chart", "spider_plot"]

_LOW_COLOUR = "#4c72b0"
_HIGH_COLOUR = "#dd8452"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ensure_ax(ax: Any, figsize: tuple[float, float]):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _validate_inputs(
    base: Mapping[str, Any], ranges: Mapping[str, Sequence[float]]
) -> dict[str, tuple[float, float, float]]:
    """Return ``{name: (low, base, high)}`` as floats, validating everything."""
    if not isinstance(base, Mapping):
        raise TypeError("base must be a mapping of input name -> base value")
    if not isinstance(ranges, Mapping):
        raise TypeError("ranges must be a mapping of input name -> (low, high)")
    if len(ranges) == 0:
        raise ValueError("ranges is empty; give at least one input to vary")
    missing = [name for name in ranges if name not in base]
    if missing:
        raise KeyError(f"inputs in ranges but not in base: {missing}")

    out: dict[str, tuple[float, float, float]] = {}
    for name, rng in ranges.items():
        try:
            low, high = rng
        except (TypeError, ValueError):
            raise ValueError(
                f"range for {name!r} must be a (low, high) pair, got {rng!r}"
            ) from None
        try:
            low, high, mid = float(low), float(high), float(base[name])
        except (TypeError, ValueError):
            raise TypeError(
                f"low/base/high for {name!r} must be numeric to vary it"
            ) from None
        if not np.all(np.isfinite([low, mid, high])):
            raise ValueError(f"low/base/high for {name!r} must be finite")
        if low > high:
            raise ValueError(
                f"range for {name!r} has low > high ({low} > {high}); "
                "pass (low, high) in increasing order"
            )
        if not low <= mid <= high:
            warnings.warn(
                f"base value of {name!r} ({mid}) lies outside its range "
                f"[{low}, {high}]",
                stacklevel=3,
            )
        out[name] = (low, mid, high)
    return out


def _make_evaluator(
    model: Callable[..., Any], base: Mapping[str, Any], unpack: bool
) -> Callable[[str | None, float | None], float]:
    if not callable(model):
        raise TypeError("model must be callable")

    def evaluate(name: str | None, value: float | None) -> float:
        inputs = dict(base)
        if name is not None:
            inputs[name] = value
        result = model(**inputs) if unpack else model(inputs)
        try:
            result = float(np.asarray(result, dtype=float).item())
        except (TypeError, ValueError):
            raise TypeError(
                "model must return a single number; got "
                f"{type(result).__name__}"
                + (f" when {name}={value!r}" if name is not None else "")
            ) from None
        if not np.isfinite(result):
            where = f" when {name}={value!r}" if name is not None else " at base"
            raise ValueError(f"model returned a non-finite value ({result}){where}")
        return result

    return evaluate


def _grid(low: float, mid: float, high: float, n_points: int) -> np.ndarray:
    """Evenly spaced grid over [low, high] that always contains ``mid``."""
    grid = np.linspace(low, high, n_points)
    if low <= mid <= high:
        grid = np.union1d(grid, [mid])
    return grid


# ---------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------


def one_way_sensitivity(
    model: Callable[..., Any],
    base: Mapping[str, Any],
    ranges: Mapping[str, Sequence[float]],
    *,
    n_points: int | None = None,
    unpack: bool = True,
) -> pd.DataFrame:
    """One-way (one-at-a-time) sensitivity of a model output to its inputs.

    Each input in ``ranges`` is set to its low and then its high value while
    every other input stays at its ``base`` value.

    Parameters
    ----------
    model : callable
        Returns a single number.  Called as ``model(**inputs)`` (or
        ``model(inputs)`` with ``unpack=False``).
    base : mapping
        Base-case value for every model input.  Inputs that are not in
        ``ranges`` are held fixed and may be non-numeric.
    ranges : mapping
        ``{name: (low, high)}`` for each input to vary.
    n_points : int, optional
        Also evaluate each input on an evenly spaced grid of ``n_points``
        values (at least 3).  The swing then covers the true output range over
        the interval, and ``monotonic`` reports whether the response is
        monotonic.  Without a grid only the end points are evaluated, which
        understates the swing of a model whose output peaks inside the range.
    unpack : bool, default True
        Pass inputs as keyword arguments (True) or as one dict (False).

    Returns
    -------
    pandas.DataFrame
        Indexed by input name, sorted by ``swing`` (largest first, ties keep
        the order of ``ranges``), with columns ``input_low``, ``input_base``,
        ``input_high``, ``output_low``, ``output_high``, ``output_min``,
        ``output_max``, ``swing`` (``output_max - output_min``, base included)
        and ``monotonic`` (``None`` when no grid was evaluated).  The base
        output is stored in ``df.attrs["base_output"]``.
    """
    if n_points is not None and (
        isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer))
    ):
        raise TypeError("n_points must be an integer or None")
    if n_points is not None and n_points < 3:
        raise ValueError("n_points must be at least 3")
    spec = _validate_inputs(base, ranges)
    evaluate = _make_evaluator(model, base, unpack)
    base_output = evaluate(None, None)

    rows = []
    for name, (low, mid, high) in spec.items():
        out_low = evaluate(name, low)
        out_high = evaluate(name, high)
        values = [base_output, out_low, out_high]
        monotonic = None
        if n_points is not None:
            grid = _grid(low, mid, high, n_points)
            known = {low: out_low, high: out_high, mid: base_output}
            curve = np.array(
                [known[v] if v in known else evaluate(name, v) for v in grid]
            )
            values.extend(curve.tolist())
            diffs = np.diff(curve)
            monotonic = bool(np.all(diffs >= 0) or np.all(diffs <= 0))
        rows.append(
            {
                "variable": name,
                "input_low": low,
                "input_base": mid,
                "input_high": high,
                "output_low": out_low,
                "output_high": out_high,
                "output_min": min(values),
                "output_max": max(values),
                "swing": max(values) - min(values),
                "monotonic": monotonic,
            }
        )

    table = pd.DataFrame(rows).set_index("variable")
    table = table.sort_values("swing", ascending=False, kind="stable")
    table.attrs["base_output"] = base_output
    return table


# ---------------------------------------------------------------------------
# tornado chart
# ---------------------------------------------------------------------------


def _coerce_table(
    data: Any, low: str | None, high: str | None
) -> tuple[pd.DataFrame, str, str]:
    if isinstance(data, Mapping):
        rows = {}
        for name, pair in data.items():
            try:
                a, b = pair
            except (TypeError, ValueError):
                raise ValueError(
                    f"mapping value for {name!r} must be an "
                    f"(output_low, output_high) pair, got {pair!r}"
                ) from None
            rows[name] = (a, b)
        frame = pd.DataFrame.from_dict(
            rows, orient="index", columns=["output_low", "output_high"]
        )
        return frame, "output_low", "output_high"
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a DataFrame or a {name: (low, high)} mapping")

    if low is None and high is None:
        for cand in (("output_low", "output_high"), ("low", "high")):
            if set(cand) <= set(data.columns):
                low, high = cand
                break
        else:
            raise KeyError(
                "could not find low/high output columns; expected "
                "'output_low'/'output_high' or 'low'/'high', or pass low= and high="
            )
    elif low is None or high is None:
        raise ValueError("pass both low= and high= column names, or neither")
    for col in (low, high):
        if col not in data.columns:
            raise KeyError(f"column {col!r} not in data")
    return data, low, high


def _fmt(fmt: str | Callable[[float], str], value: float) -> str:
    return fmt(value) if callable(fmt) else fmt.format(value)


def tornado_chart(
    data: pd.DataFrame | Mapping[str, Sequence[float]],
    base: float | None = None,
    *,
    low: str | None = None,
    high: str | None = None,
    top_n: int | None = None,
    sort: bool = True,
    show_ranges: bool = True,
    annotate: bool = True,
    fmt: str | Callable[[float], str] = "{:,.4g}",
    colors: tuple[str, str] = (_LOW_COLOUR, _HIGH_COLOUR),
    legend_labels: tuple[str, str] = ("Low input", "High input"),
    title: str | None = "Tornado chart",
    xlabel: str = "Output",
    ax: Any = None,
):
    """Draw a tornado chart of one-way sensitivities.

    Each input gets one row with two bars that start at the base-case output:
    one to the output at the input's low value and one to the output at its
    high value.  Rows are ordered by swing, largest at the top.

    Parameters
    ----------
    data : DataFrame or mapping
        The result of :func:`one_way_sensitivity`, any DataFrame indexed by
        input name with low/high output columns, or a mapping
        ``{name: (output_at_low_input, output_at_high_input)}``.
    base : float, optional
        Base-case output.  Defaults to ``data.attrs["base_output"]`` (set by
        :func:`one_way_sensitivity`); required otherwise.
    low, high : str, optional
        Column names of the outputs at the low/high input.  Detected
        automatically from ``output_low``/``output_high`` or ``low``/``high``.
    top_n : int, optional
        Show only the ``top_n`` inputs with the largest swing.
    sort : bool, default True
        Order rows by swing.  With False the input order is kept (first row at
        the top).
    show_ranges : bool, default True
        Append ``[input_low, input_high]`` to each row label when the table has
        ``input_low``/``input_high`` columns.
    annotate : bool, default True
        Write the output value at the end of each bar.
    fmt : str or callable, default ``"{:,.4g}"``
        Format for annotations, range labels and the base label.
    colors, legend_labels : pair of str
        Colours and legend entries for the low-input and high-input bars.
    title, xlabel : str
        Axis title (None for no title) and x-axis label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The rows actually drawn, in display order (top first) and with
        ``swing`` added, are attached as ``ax.sensitivity``.

    Notes
    -----
    When an input pushes the output the same way at both ends of its range
    (a non-monotonic response) the two bars lie on the same side of the base
    line; the shorter one is drawn on top of the longer so both stay visible.
    The swing includes ``output_min``/``output_max`` when the table has them,
    so a grid evaluated by :func:`one_way_sensitivity` ranks such inputs by
    their full output range, and a black whisker marks that range on rows
    where it extends past the bars.
    """
    table, low, high = _coerce_table(data, low, high)
    if base is None:
        base = table.attrs.get("base_output") if hasattr(table, "attrs") else None
        if base is None:
            raise ValueError(
                "base output is required (pass base=, or use the result of "
                "one_way_sensitivity which stores it)"
            )
    try:
        base = float(base)
    except (TypeError, ValueError):
        raise TypeError("base must be a number") from None
    if not np.isfinite(base):
        raise ValueError("base must be finite")
    if top_n is not None and (
        isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer))
    ):
        raise TypeError("top_n must be an integer or None")
    if top_n is not None and top_n < 1:
        raise ValueError("top_n must be at least 1")

    def numeric(col: str) -> np.ndarray:
        try:
            return pd.to_numeric(table[col], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError):
            raise TypeError(f"column {col!r} must be numeric") from None

    lo_vals, hi_vals = numeric(low), numeric(high)
    if np.isinf(lo_vals).any() or np.isinf(hi_vals).any():
        raise ValueError("low/high outputs must be finite (found inf)")
    out_min = np.minimum(np.minimum(lo_vals, hi_vals), base)
    out_max = np.maximum(np.maximum(lo_vals, hi_vals), base)
    # a grid evaluated by one_way_sensitivity may reach beyond the end points
    if "output_min" in table.columns:
        extra = pd.to_numeric(table["output_min"], errors="coerce").to_numpy(float)
        out_min = np.where(np.isfinite(extra), np.minimum(out_min, extra), out_min)
    if "output_max" in table.columns:
        extra = pd.to_numeric(table["output_max"], errors="coerce").to_numpy(float)
        out_max = np.where(np.isfinite(extra), np.maximum(out_max, extra), out_max)

    columns = {"output_low": lo_vals, "output_high": hi_vals}
    has_ranges = {"input_low", "input_high"} <= set(table.columns)
    if has_ranges:
        columns["input_low"] = table["input_low"].to_numpy()
        columns["input_high"] = table["input_high"].to_numpy()
    columns["output_min"] = out_min
    columns["output_max"] = out_max
    columns["swing"] = out_max - out_min
    frame = pd.DataFrame(columns, index=table.index.copy())

    bad = np.isnan(lo_vals) | np.isnan(hi_vals)
    if bad.any():
        dropped = [str(i) for i in frame.index[bad]]
        warnings.warn(
            f"dropping {int(bad.sum())} input(s) with missing outputs: {dropped}",
            stacklevel=2,
        )
        frame = frame.loc[~bad]
    if frame.empty:
        raise ValueError("no inputs with finite low/high outputs to plot")

    if sort:
        frame = frame.sort_values("swing", ascending=False, kind="stable")
    if top_n is not None:
        frame = frame.iloc[:top_n]

    n = len(frame)
    ax = _ensure_ax(ax, figsize=(8.0, max(2.5, 0.5 * n + 1.5)))
    y = np.arange(n)[::-1]  # first row at the top
    height = 0.6

    labels = []
    for name, row in frame.iterrows():
        label = str(name)
        if show_ranges and has_ranges:
            label += (
                f"  [{_fmt(fmt, float(row['input_low']))}, "
                f"{_fmt(fmt, float(row['input_high']))}]"
            )
        labels.append(label)

    span = float(np.max(frame["swing"])) or max(abs(base), 1.0)
    pad = 0.01 * span
    cols = ["output_low", "output_high", "output_min", "output_max"]
    for yi, (lo, hi, omin, omax) in zip(y, frame[cols].to_numpy(), strict=True):
        if omin < min(lo, hi, base) or omax > max(lo, hi, base):
            # the output leaves the bars somewhere inside the input range
            ax.errorbar(
                (omin + omax) / 2,
                yi,
                xerr=(omax - omin) / 2,
                fmt="none",
                ecolor="black",
                elinewidth=1.0,
                capsize=4,
                zorder=4,
            )
        bars = [(lo, colors[0]), (hi, colors[1])]
        # draw the longer bar first so a shorter same-side bar stays visible
        bars.sort(key=lambda b: abs(b[0] - base), reverse=True)
        for value, colour in bars:
            ax.barh(
                yi,
                value - base,
                left=base,
                height=height,
                color=colour,
                edgecolor="white",
                linewidth=0.5,
            )
        if annotate:
            for value in {lo, hi}:
                if value == base:
                    continue
                right = value > base
                ax.text(
                    value + (pad if right else -pad),
                    yi,
                    _fmt(fmt, value),
                    ha="left" if right else "right",
                    va="center",
                    fontsize=8,
                )

    ax.axvline(base, color="black", linewidth=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.75, n - 0.25)
    if annotate:
        # leave room for the value labels outside the bars
        ax.margins(x=0.12)
    ax.set_xlabel(f"{xlabel} (base = {_fmt(fmt, base)})")
    if title:
        ax.set_title(title)

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=colors[0], label=legend_labels[0]),
            Patch(color=colors[1], label=legend_labels[1]),
        ],
        loc="best",
        fontsize=8,
    )
    ax.sensitivity = frame
    return ax


# ---------------------------------------------------------------------------
# spider plot
# ---------------------------------------------------------------------------


def spider_plot(
    model: Callable[..., Any],
    base: Mapping[str, Any],
    ranges: Mapping[str, Sequence[float]],
    *,
    n_points: int = 21,
    x: str = "percent",
    unpack: bool = True,
    title: str | None = "Spider plot",
    ylabel: str = "Output",
    ax: Any = None,
):
    """Plot the output of ``model`` as each input moves across its range.

    One line per input; every line passes through the base case.

    Parameters
    ----------
    model, base, ranges, unpack
        As in :func:`one_way_sensitivity`.
    n_points : int, default 21
        Grid points per input (the base value is always added).
    x : {"percent", "position"}, default "percent"
        x-axis.  ``"percent"`` is the percentage change of the input from its
        base value (requires non-zero base values).  ``"position"`` places
        each input's low value at -1, base at 0 and high at +1, which works for
        any base and for asymmetric ranges.
    title, ylabel : str
        Axis title (None for no title) and y-axis label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The evaluated curves are attached as ``ax.spider``: a long DataFrame
        with columns ``variable``, ``input``, ``x`` and ``output``; the base
        output is in ``ax.spider.attrs["base_output"]``.
    """
    if x not in ("percent", "position"):
        raise ValueError("x must be 'percent' or 'position'")
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
        raise TypeError("n_points must be an integer")
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    spec = _validate_inputs(base, ranges)
    if x == "percent":
        zero = [name for name, (_, mid, _) in spec.items() if mid == 0]
        if zero:
            raise ValueError(
                f"percent change is undefined for inputs with base value 0: {zero}; "
                "use x='position'"
            )
    evaluate = _make_evaluator(model, base, unpack)
    base_output = evaluate(None, None)

    records = []
    for name, (low, mid, high) in spec.items():
        for value in _grid(low, mid, high, n_points):
            if x == "percent":
                pos = (value - mid) / abs(mid) * 100.0
            elif value < mid:
                pos = (value - mid) / (mid - low)
            elif value > mid:
                pos = (value - mid) / (high - mid)
            else:
                pos = 0.0
            output = base_output if value == mid else evaluate(name, value)
            records.append(
                {"variable": name, "input": value, "x": pos, "output": output}
            )
    curves = pd.DataFrame(records)
    curves.attrs["base_output"] = base_output

    ax = _ensure_ax(ax, figsize=(7.0, 5.0))
    for name, group in curves.groupby("variable", sort=False):
        ax.plot(group["x"], group["output"], marker="o", markersize=3, label=name)
    ax.axhline(base_output, color="grey", linewidth=0.8, linestyle="--")
    ax.axvline(0.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel(
        "Change in input from base (%)"
        if x == "percent"
        else "Input position (-1 = low, 0 = base, +1 = high)"
    )
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)
    ax.spider = curves
    return ax
