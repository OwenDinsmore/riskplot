"""
Distribution plots including violin plots, box plots, and density comparisons.
"""

from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde

from ..base import ColorScheme, PlotConfig, RiskVisualization

# ``np.trapz`` was removed in NumPy 2.x in favour of ``np.trapezoid`` (added in
# 2.0); support both so the package keeps working across the declared range.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _safe_kde(data: np.ndarray, bandwidth=None, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a Gaussian KDE over the data range.

    Returns empty arrays when a KDE is undefined: fewer than two finite
    observations or zero variance (``gaussian_kde`` raises ``LinAlgError`` on
    singular data). Callers are expected to fall back to a degenerate drawing.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size < 2 or np.ptp(data) == 0:
        return np.array([]), np.array([])
    try:
        kde = gaussian_kde(data, bw_method=bandwidth)
    except np.linalg.LinAlgError:
        return np.array([]), np.array([])
    x_range = np.linspace(data.min(), data.max(), n_points)
    return x_range, kde(x_range)


class DistributionPlot(RiskVisualization):
    """Base class for distribution visualizations."""

    def _calculate_kde(self, data: np.ndarray, bandwidth: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Calculate kernel density estimation.

        Returns empty arrays for empty, single-valued or constant input.
        """
        return _safe_kde(data, bandwidth)


class ViolinPlot(DistributionPlot):
    """Enhanced violin plots for risk distribution analysis."""

    def plot(
        self,
        data: pd.DataFrame,
        category_col: str,
        value_col: str,
        group_col: str | None = None,
        show_box: bool = True,
        show_median: bool = True,
        show_mean: bool = True,
        show_outliers: bool = True,
        bandwidth: float = 0.1,
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create violin plots for distribution comparison.

        Parameters
        ----------
        data : pd.DataFrame
            Input data
        category_col : str
            Column for categories (x-axis)
        value_col : str
            Column for values (y-axis)
        group_col : str, optional
            Column for grouping (creates split violins)
        show_box : bool, default True
            Whether to show box plot inside violin
        show_median : bool, default True
            Whether to show median line
        show_mean : bool, default True
            Whether to show mean marker
        show_outliers : bool, default True
            Whether to show outliers
        bandwidth : float, default 0.1
            KDE bandwidth parameter
        **kwargs
            Additional arguments

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        fig, ax = self._setup_figure(**kwargs)
        self._validate_data(data, [category_col, value_col])

        categories = data[category_col].unique()
        n_categories = len(categories)
        style = dict(show_box=show_box, show_median=show_median, show_mean=show_mean,
                     show_outliers=show_outliers, bandwidth=bandwidth)

        if group_col:
            groups = data[group_col].unique()
            n_groups = len(groups)
            width = 0.35
            positions = []

            for i, category in enumerate(categories):
                for j, group in enumerate(groups):
                    pos = i + (j - n_groups/2 + 0.5) * width
                    positions.append(pos)

                    subset = data[(data[category_col] == category) & (data[group_col] == group)]
                    if not subset.empty:
                        values = subset[value_col].dropna().values
                        self._create_violin(ax, pos, values, width/2,
                                          color=plt.cm.Set1(j), label=group if i == 0 else "",
                                          **style)

        else:
            for i, category in enumerate(categories):
                subset = data[data[category_col] == category]
                if not subset.empty:
                    values = subset[value_col].dropna().values
                    self._create_violin(ax, i, values, 0.4, color=plt.cm.Set1(0), **style)

        # Customize plot
        ax.set_xticks(range(n_categories))
        ax.set_xticklabels(categories)
        ax.set_xlabel(category_col.replace('_', ' ').title())
        ax.set_ylabel(value_col.replace('_', ' ').title())
        ax.set_title(kwargs.get('title', 'Distribution Comparison'))

        if group_col and ax.get_legend_handles_labels()[0]:
            ax.legend()

        plt.tight_layout()
        return fig, ax

    def _create_violin(self, ax, position, values, width, color, label="",
                       show_box=True, show_median=True, show_mean=True,
                       show_outliers=True, bandwidth=0.1):
        """Create a single violin plot."""
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return

        x_range, density = self._calculate_kde(values, bandwidth=bandwidth)
        if len(density) > 0 and density.max() > 0:
            # Normalize density for width
            density_norm = density / density.max() * width
            ax.fill_betweenx(x_range, position - density_norm, position + density_norm,
                             alpha=0.7, color=color, label=label)
        else:
            # Degenerate sample (one point or constant): no density to draw, so
            # mark the single value with a flat bar of the violin's width.
            ax.plot([position - width, position + width], [values[0], values[0]],
                    color=color, linewidth=3, alpha=0.9, label=label)

        q25, median, q75 = np.percentile(values, [25, 50, 75])

        if show_box:
            ax.plot([position - width/4, position + width/4], [q25, q25], 'k-', linewidth=1)
            ax.plot([position - width/4, position + width/4], [q75, q75], 'k-', linewidth=1)
            ax.plot([position, position], [q25, q75], 'k-', linewidth=2)

        if show_median:
            ax.plot([position - width/3, position + width/3], [median, median], 'w-', linewidth=2)

        if show_mean:
            ax.scatter(position, np.mean(values), s=50, c='red', marker='D', zorder=3)

        if show_outliers:
            # Tukey fences: points beyond 1.5 * IQR from the quartiles.
            iqr = q75 - q25
            mask = (values < q25 - 1.5 * iqr) | (values > q75 + 1.5 * iqr)
            if mask.any():
                ax.scatter(np.full(mask.sum(), position), values[mask], s=12,
                           facecolors='none', edgecolors='k', zorder=3)


def _boxplot(ax, box_data, labels, show_fliers, notch):
    """Draw a box plot and label its ticks.

    The ``labels=`` keyword of ``Axes.boxplot`` was renamed ``tick_labels`` in
    Matplotlib 3.9 and removed in 3.11, so set the tick labels explicitly to
    work on every supported Matplotlib version.
    """
    bp = ax.boxplot(box_data, patch_artist=True, showfliers=show_fliers, notch=notch)
    ax.set_xticks(range(1, len(box_data) + 1))
    ax.set_xticklabels([str(lbl) for lbl in labels])
    return bp


class BoxPlot(DistributionPlot):
    """Enhanced box plots with risk-specific features."""

    def plot(
        self,
        data: pd.DataFrame,
        category_col: str,
        value_col: str,
        group_col: str | None = None,
        show_fliers: bool = True,
        notch: bool = False,
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """Create enhanced box plots."""
        fig, ax = self._setup_figure(**kwargs)
        self._validate_data(data, [category_col, value_col])

        if group_col:
            categories = data[category_col].unique()
            groups = data[group_col].unique()

            box_data = []
            labels = []
            colors = []

            for category in categories:
                for group in groups:
                    subset = data[(data[category_col] == category) & (data[group_col] == group)]
                    if not subset.empty:
                        box_data.append(subset[value_col].dropna().values)
                        labels.append(f"{category}\n{group}")
                        colors.append(plt.cm.Set1(list(groups).index(group)))

            bp = _boxplot(ax, box_data, labels, show_fliers, notch)

            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        else:
            categories = data[category_col].unique()
            box_data = [data[data[category_col] == cat][value_col].dropna().values for cat in categories]

            bp = _boxplot(ax, box_data, categories, show_fliers, notch)

            for patch in bp['boxes']:
                patch.set_facecolor(plt.cm.Set1(0))
                patch.set_alpha(0.7)

        ax.set_xlabel(category_col.replace('_', ' ').title())
        ax.set_ylabel(value_col.replace('_', ' ').title())
        ax.set_title(kwargs.get('title', 'Box Plot Comparison'))

        plt.tight_layout()
        return fig, ax


class DensityComparison(DistributionPlot):
    """Compare multiple distributions using density plots."""

    def plot(
        self,
        data: pd.DataFrame,
        category_col: str,
        value_col: str,
        normalize: bool = True,
        fill_alpha: float = 0.3,
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create overlapping density plots.

        Parameters
        ----------
        data : pd.DataFrame
            Input data
        category_col : str
            Column for categories
        value_col : str
            Column for values
        normalize : bool, default True
            Whether to normalize densities
        fill_alpha : float, default 0.3
            Transparency for filled areas
        **kwargs
            Additional arguments

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        fig, ax = self._setup_figure(**kwargs)
        self._validate_data(data, [category_col, value_col])

        categories = data[category_col].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(categories)))

        for i, (category, color) in enumerate(zip(categories, colors)):
            subset = data[data[category_col] == category]
            values = subset[value_col].dropna().values

            if len(values) > 1:
                x_range, density = self._calculate_kde(values)

                if len(density) == 0:
                    continue

                if normalize:
                    density = density / _trapezoid(density, x_range)

                ax.plot(x_range, density, color=color, linewidth=2, label=category)
                ax.fill_between(x_range, density, alpha=fill_alpha, color=color)

        ax.set_xlabel(value_col.replace('_', ' ').title())
        ax.set_ylabel('Density')
        ax.set_title(kwargs.get('title', 'Density Comparison'))
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

        plt.tight_layout()
        return fig, ax


class QQPlot(DistributionPlot):
    """Q-Q plots for distribution analysis."""

    def plot(
        self,
        data: pd.DataFrame,
        value_col: str,
        distribution: str = 'norm',
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create Q-Q plot against theoretical distribution.

        Parameters
        ----------
        data : pd.DataFrame
            Input data
        value_col : str
            Column for values
        distribution : str, default 'norm'
            Theoretical distribution ('norm', 't', 'lognorm', etc.)
        **kwargs
            Additional arguments

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        fig, ax = self._setup_figure(**kwargs)
        self._validate_data(data, [value_col])

        values = data[value_col].dropna().values

        dist = getattr(stats, distribution, None)
        if not isinstance(dist, stats.rv_continuous):
            raise ValueError(
                f"Unknown continuous distribution {distribution!r}; expected the "
                "name of a scipy.stats continuous distribution (e.g. 'norm', 't')."
            )

        # probplot fits loc/scale by least squares on the plot itself, but shape
        # parameters (t's df, lognorm's s, gamma's a, ...) must be supplied.
        # Estimate them by maximum likelihood; ``fit`` returns shapes first,
        # followed by loc and scale.
        sparams = tuple(dist.fit(values)[:dist.numargs]) if dist.numargs else ()
        stats.probplot(values, dist=dist, sparams=sparams, plot=ax)

        ax.set_title(f'Q-Q Plot vs {distribution.title()} Distribution')
        plt.tight_layout()
        return fig, ax


def risk_distribution_summary(
    data: pd.DataFrame,
    value_col: str,
    **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create a comprehensive risk distribution summary.

    Parameters
    ----------
    data : pd.DataFrame
        Input data
    value_col : str
        Column for values
    **kwargs
        Additional arguments

    Returns
    -------
    fig, ax : matplotlib Figure and Axes (2x2 subplot)
    """
    values = data[value_col].dropna().values
    if len(values) == 0:
        raise ValueError(f"Column {value_col!r} has no non-missing values to summarize")

    fig, axes = plt.subplots(2, 2, figsize=kwargs.get('figsize', (12, 10)))
    fig.suptitle(f'Risk Distribution Summary: {value_col}', fontsize=14)

    # Histogram
    axes[0, 0].hist(values, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(np.mean(values), color='red', linestyle='--', label='Mean')
    axes[0, 0].axvline(np.median(values), color='green', linestyle='--', label='Median')
    axes[0, 0].set_title('Histogram')
    axes[0, 0].legend()

    # Box plot
    bp = axes[0, 1].boxplot(values, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightcoral')
    axes[0, 1].set_title('Box Plot')

    # Q-Q plot
    stats.probplot(values, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot (Normal)')

    # Density plot
    x_range, density = _safe_kde(values)
    if len(density) > 0:
        axes[1, 1].plot(x_range, density, 'b-', linewidth=2)
        axes[1, 1].fill_between(x_range, density, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'KDE undefined\n(fewer than 2 distinct values)',
                        ha='center', va='center', transform=axes[1, 1].transAxes)
    axes[1, 1].set_title('Kernel Density')

    # Add statistics text
    stats_text = f"""Statistics:
Mean: {np.mean(values):.3f}
Std: {np.std(values):.3f}
Skew: {stats.skew(values):.3f}
Kurt: {stats.kurtosis(values):.3f}
VaR 95%: {np.percentile(values, 5):.3f}
VaR 99%: {np.percentile(values, 1):.3f}"""

    fig.text(0.02, 0.02, stats_text, fontsize=10, verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    return fig, axes