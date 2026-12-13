"""
Risk heatmap visualizations for correlation matrices and risk grids.
"""

import warnings
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from ..base import ColorScheme, PlotConfig, RiskVisualization


class RiskHeatmap(RiskVisualization):
    """Risk heatmap for correlation matrices, risk grids, and exposure maps."""

    def plot(
        self,
        data: pd.DataFrame,
        x_col: str | None = None,
        y_col: str | None = None,
        value_col: str | None = None,
        annot: bool = True,
        fmt: str = '.2f',
        cmap: str = 'RdYlGn_r',
        center: float | None = None,
        square: bool = True,
        linewidths: float = 0.5,
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create a risk heatmap.

        Parameters
        ----------
        data : pd.DataFrame
            Data for heatmap. Can be:
            - Correlation matrix (square DataFrame)
            - Long format with x_col, y_col, value_col
            - Pivot table format
        x_col : str, optional
            Column for x-axis (required for long format)
        y_col : str, optional
            Column for y-axis (required for long format)
        value_col : str, optional
            Column for values (required for long format)
        annot : bool, default True
            Whether to annotate cells with values
        fmt : str, default '.2f'
            Format string for annotations
        cmap : str, default 'RdYlGn_r'
            Colormap name
        center : float, optional
            Value at which to center the colormap
        square : bool, default True
            Whether to make cells square
        linewidths : float, default 0.5
            Width of lines between cells
        **kwargs
            Additional arguments

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        fig, ax = self._setup_figure(**kwargs)

        # Process data based on format
        if x_col and y_col and value_col:
            # Long format - pivot to matrix
            heatmap_data = data.pivot(index=y_col, columns=x_col, values=value_col)
        elif data.index.equals(data.columns):
            # Already a correlation matrix
            heatmap_data = data
        else:
            # Assume it's already in the right format
            heatmap_data = data

        # Create heatmap
        im = ax.imshow(
            heatmap_data.values,
            cmap=cmap,
            aspect='auto' if not square else 'equal',
            interpolation='nearest'
        )

        # Center colormap if requested
        if center is not None:
            vmax = max(abs(heatmap_data.values.min() - center),
                      abs(heatmap_data.values.max() - center))
            im.set_clim(center - vmax, center + vmax)

        # Set ticks and labels
        ax.set_xticks(range(len(heatmap_data.columns)))
        ax.set_yticks(range(len(heatmap_data.index)))
        ax.set_xticklabels(heatmap_data.columns, rotation=45, ha='right')
        ax.set_yticklabels(heatmap_data.index)

        # Add grid lines
        if linewidths > 0:
            for i in range(len(heatmap_data.index) + 1):
                ax.axhline(i - 0.5, color='white', linewidth=linewidths)
            for j in range(len(heatmap_data.columns) + 1):
                ax.axvline(j - 0.5, color='white', linewidth=linewidths)

        # Annotations
        if annot:
            for i in range(len(heatmap_data.index)):
                for j in range(len(heatmap_data.columns)):
                    value = heatmap_data.iloc[i, j]
                    if not np.isnan(value):
                        text_color = 'white' if abs(value) > 0.5 else 'black'
                        ax.text(j, i, format(value, fmt),
                               ha='center', va='center', color=text_color)

        # Colorbar
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('Value', rotation=270, labelpad=15)

        # Title
        title = kwargs.get('title', 'Risk Heatmap')
        ax.set_title(title)

        plt.tight_layout()
        return fig, ax


def correlation_heatmap(
    data: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = 'pearson',
    **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create a correlation heatmap.

    Parameters
    ----------
    data : pd.DataFrame
        Input data
    columns : list, optional
        Columns to include in correlation
    method : str, default 'pearson'
        Correlation method ('pearson', 'spearman', 'kendall')
    **kwargs
        Arguments passed to RiskHeatmap.plot()

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if columns:
        corr_data = data[columns].corr(method=method)
    else:
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        corr_data = data[numeric_cols].corr(method=method)

    heatmap = RiskHeatmap()
    return heatmap.plot(
        corr_data,
        center=0,
        cmap='RdBu_r',
        title=f'{method.title()} Correlation Matrix',
        **kwargs
    )


def _risk_axis_levels(
    values: pd.Series,
    labels: list[str],
    value_range: tuple[float, float] | None,
    axis_name: str,
) -> np.ndarray:
    """Map one axis of risk data onto integer matrix levels ``0..len(labels)-1``.

    ``values`` must already be free of missing values.  Strings (or
    categoricals) are matched case-insensitively against ``labels``; numbers are
    binned into ``len(labels)`` equal-width, right-closed bins over
    ``value_range`` (inferred when ``None``: ``(0, 1)`` for values in the unit
    interval, ``(0.5, n + 0.5)`` for an integer ``1..n`` ordinal scale,
    otherwise the observed range with a warning).
    """
    n = len(labels)
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(
        values
    ):
        lookup = {str(label).strip().lower(): k for k, label in enumerate(labels)}
        keys = values.astype(str).str.strip().str.lower()
        unknown = sorted(set(values[~keys.isin(lookup)].astype(str)))
        if unknown:
            raise ValueError(
                f"{axis_name} values {unknown} do not match the {axis_name} "
                f"bin labels {list(labels)}"
            )
        return keys.map(lookup).to_numpy(dtype=int)

    x = values.to_numpy(dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{axis_name} values must be finite")

    if value_range is None:
        lo_obs, hi_obs = float(x.min()), float(x.max())
        is_int = bool(np.all(x == np.round(x)))
        if is_int and lo_obs >= 1 and hi_obs <= n and hi_obs > 1:
            value_range = (0.5, n + 0.5)
        elif lo_obs >= 0 and hi_obs <= 1:
            value_range = (0.0, 1.0)
        else:
            warnings.warn(
                f"{axis_name} values span [{lo_obs:g}, {hi_obs:g}], which is "
                f"neither the unit interval nor a 1..{n} ordinal scale; binning "
                f"over the observed range. Pass {axis_name}_range=(low, high) "
                "to fix the scale.",
                UserWarning,
                stacklevel=3,
            )
            if hi_obs > lo_obs:
                value_range = (lo_obs, hi_obs)
            else:
                value_range = (lo_obs - 0.5, hi_obs + 0.5)

    lo, hi = (float(v) for v in value_range)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        raise ValueError(
            f"{axis_name}_range must be (low, high) with low < high, "
            f"got {value_range!r}"
        )
    outside = (x < lo) | (x > hi)
    if outside.any():
        warnings.warn(
            f"{int(outside.sum())} {axis_name} value(s) fall outside "
            f"[{lo:g}, {hi:g}] and were clipped to the edge bins.",
            UserWarning,
            stacklevel=3,
        )
    edges = np.linspace(lo, hi, n + 1)
    # Right-closed bins, like pandas.cut: (e0, e1], (e1, e2], ...; the lowest
    # edge itself belongs to the first bin.
    return np.clip(np.searchsorted(edges[1:-1], x, side="left"), 0, n - 1)


def _cell_offsets(count: int, radius: float = 0.28) -> list[tuple[float, float]]:
    """Deterministic in-cell offsets so markers sharing a cell do not overlap."""
    if count <= 1:
        return [(0.0, 0.0)] * count
    angles = np.pi / 2 - 2 * np.pi * np.arange(count) / count
    return [(radius * np.cos(a), radius * np.sin(a)) for a in angles]


def risk_matrix(
    data: pd.DataFrame,
    probability_col: str | None = None,
    impact_col: str | None = None,
    label_col: str | None = None,
    prob_bins: list[str] | None = None,
    impact_bins: list[str] | None = None,
    *,
    prob_range: tuple[float, float] | None = None,
    impact_range: tuple[float, float] | None = None,
    title: str = 'Risk Matrix',
    ax: plt.Axes | None = None,
    colorbar: bool = True,
    **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create a risk matrix (probability vs impact).

    Each risk is placed in the cell for its probability and impact level.  The
    scale is fixed, not stretched to the data, so a risk with probability 0.1
    always lands in the lowest probability column however few risks are
    plotted.  Higher impact is drawn towards the top.

    Parameters
    ----------
    data : pd.DataFrame
        Risk data, one row per risk.  Rows with a missing probability or
        impact are skipped with a warning.
    probability_col : str
        Column containing probability values.  ``x_col`` is accepted as an
        alias.
    impact_col : str
        Column containing impact values.  ``y_col`` is accepted as an alias.
    label_col : str, optional
        Column containing risk labels
    prob_bins : list, optional
        Custom probability bin labels (default: five levels, Very Low..Very High)
    impact_bins : list, optional
        Custom impact bin labels (default: five levels, Negligible..Severe)
    prob_range, impact_range : (float, float), optional
        Value range split into equal-width, right-closed bins (one per label).
        Inferred when omitted: ``(0, 1)`` if all values lie in the unit
        interval; ``(0.5, n + 0.5)`` if the values are integers ``1..n`` (a
        1-to-n ordinal scale, ``n`` = number of bins); otherwise the observed
        range, with a warning.  Values outside the range are clipped to the edge
        bins with a warning.  Columns of strings are matched to the bin labels
        (case-insensitive) instead.
    title : str, default 'Risk Matrix'
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    colorbar : bool, default True
        Whether to add a risk-level colorbar.
    **kwargs
        ``figsize`` (used when ``ax`` is not given).

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if probability_col is None:
        probability_col = kwargs.pop('x_col', None)
    if impact_col is None:
        impact_col = kwargs.pop('y_col', None)
    if probability_col is None or impact_col is None:
        raise TypeError(
            "risk_matrix() requires probability_col and impact_col "
            "(or x_col and y_col)"
        )
    missing = [
        c for c in (probability_col, impact_col, label_col)
        if c is not None and c not in data.columns
    ]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Define default bins if not provided
    if prob_bins is None:
        prob_bins = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
    if impact_bins is None:
        impact_bins = ['Negligible', 'Minor', 'Moderate', 'Major', 'Severe']
    prob_bins, impact_bins = list(prob_bins), list(impact_bins)
    if not prob_bins or not impact_bins:
        raise ValueError("prob_bins and impact_bins must be non-empty")

    created_figure = ax is None
    if created_figure:
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
    else:
        fig = ax.figure

    # Create risk level matrix (simple multiplication of the 1-based levels)
    n_prob = len(prob_bins)
    n_impact = len(impact_bins)
    risk_matrix_values = np.outer(np.arange(1, n_impact + 1), np.arange(1, n_prob + 1))

    # Create color map
    colors = ['#2E8B57', '#9ACD32', '#FFD700', '#FFA500', '#FF6347', '#DC143C']
    risk_cmap = LinearSegmentedColormap.from_list('risk', colors, N=n_prob * n_impact)

    # Plot matrix; origin='lower' puts the most severe impact at the top
    im = ax.imshow(risk_matrix_values, cmap=risk_cmap, aspect='equal', origin='lower')

    # Add grid and labels
    ax.set_xticks(range(n_prob))
    ax.set_yticks(range(n_impact))
    ax.set_xticklabels(prob_bins, rotation=45, ha='right')
    ax.set_yticklabels(impact_bins)

    # Add risk level annotations, picking a text colour that reads on the cell
    for i in range(n_impact):
        for j in range(n_prob):
            risk_level = int(risk_matrix_values[i, j])
            r, g, b, _ = im.cmap(im.norm(risk_level))
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, str(risk_level), ha='center', va='center',
                    color='black' if luminance > 0.6 else 'white',
                    fontweight='bold', alpha=0.6)

    # Plot actual data points
    valid = data[probability_col].notna() & data[impact_col].notna()
    n_dropped = int((~valid).sum())
    if n_dropped:
        warnings.warn(
            f"Skipped {n_dropped} risk(s) with a missing {probability_col!r} or "
            f"{impact_col!r} value.",
            UserWarning,
            stacklevel=2,
        )
    plotted = data.loc[valid]
    if not plotted.empty:
        cols = _risk_axis_levels(plotted[probability_col], prob_bins, prob_range, 'prob')
        rows = _risk_axis_levels(plotted[impact_col], impact_bins, impact_range, 'impact')
        labels = (
            plotted[label_col].tolist() if label_col else [None] * len(plotted)
        )

        cells: dict[tuple[int, int], list[int]] = {}
        for k, cell in enumerate(zip(rows.tolist(), cols.tolist())):
            cells.setdefault(cell, []).append(k)

        xs = np.empty(len(plotted))
        ys = np.empty(len(plotted))
        for (row, col), members in cells.items():
            for k, (dx, dy) in zip(members, _cell_offsets(len(members))):
                xs[k] = col + dx
                ys[k] = row + dy

        ax.scatter(xs, ys, s=100, c='black', marker='o', alpha=0.7,
                   edgecolors='white', zorder=3)

        for x, y, label in zip(xs, ys, labels):
            if label is not None and not pd.isna(label):
                ax.annotate(str(label), (x, y),
                            xytext=(5, 5), textcoords='offset points',
                            fontsize=8, ha='left', zorder=4)

    ax.set_xlabel('Probability')
    ax.set_ylabel('Impact')
    ax.set_title(title)

    # Add colorbar
    if colorbar:
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('Risk Level', rotation=270, labelpad=15)

    if created_figure:
        fig.tight_layout()
    return fig, ax


def exposure_heatmap(
    data: pd.DataFrame,
    entity_col: str,
    sector_col: str,
    exposure_col: str,
    **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create an exposure heatmap showing concentration risk.

    Parameters
    ----------
    data : pd.DataFrame
        Exposure data
    entity_col : str
        Column containing entity names
    sector_col : str
        Column containing sector information
    exposure_col : str
        Column containing exposure amounts
    **kwargs
        Additional arguments

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    # Aggregate exposures
    exposure_matrix = data.pivot_table(
        index=entity_col,
        columns=sector_col,
        values=exposure_col,
        aggfunc='sum',
        fill_value=0
    )

    # Sort by total exposure
    total_exposure = exposure_matrix.sum(axis=1).sort_values(ascending=False)
    exposure_matrix = exposure_matrix.loc[total_exposure.index]

    heatmap = RiskHeatmap()
    return heatmap.plot(
        exposure_matrix,
        cmap='Reds',
        title='Exposure Concentration by Entity and Sector',
        **kwargs
    )