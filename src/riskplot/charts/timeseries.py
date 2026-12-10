"""
Time series visualizations for risk monitoring and analysis.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..base import ColorScheme, DataProcessor, PlotConfig, RiskVisualization


class TimeSeriesRiskPlot(RiskVisualization):
    """Time series plots for risk monitoring."""

    def plot(
        self,
        data: pd.DataFrame,
        date_col: str,
        value_col: str,
        group_col: str | None = None,
        rolling_window: int | None = None,
        show_trend: bool = False,
        show_volatility: bool = False,
        highlight_events: dict | None = None,
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create time series risk plots.

        Parameters
        ----------
        data : pd.DataFrame
            Time series data
        date_col : str
            Column containing dates
        value_col : str
            Column containing values to plot
        group_col : str, optional
            Column for grouping multiple series
        rolling_window : int, optional
            Window size for rolling statistics
        show_trend : bool, default False
            Whether to show trend line
        show_volatility : bool, default False
            Whether to show volatility bands
        highlight_events : dict, optional
            Dictionary of events to highlight {date: label}
        **kwargs
            Additional arguments

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        fig, ax = self._setup_figure(**kwargs)
        self._validate_data(data, [date_col, value_col])

        # Convert date column to datetime
        data = data.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col)

        if group_col:
            groups = data[group_col].unique()
            colors = plt.cm.Set1(np.linspace(0, 1, len(groups)))

            for group, color in zip(groups, colors):
                subset = data[data[group_col] == group]
                ax.plot(subset[date_col], subset[value_col],
                       label=group, color=color, linewidth=2)

                # Add rolling statistics if requested
                if rolling_window:
                    rolling_mean = subset[value_col].rolling(window=rolling_window).mean()
                    ax.plot(subset[date_col], rolling_mean,
                           '--', color=color, alpha=0.7,
                           label=f'{group} ({rolling_window}d MA)')

        else:
            ax.plot(data[date_col], data[value_col], 'b-', linewidth=2)

            # Add rolling statistics
            if rolling_window:
                rolling_mean = data[value_col].rolling(window=rolling_window).mean()
                ax.plot(data[date_col], rolling_mean, 'r--', alpha=0.7,
                       label=f'{rolling_window}-period MA')

                if show_volatility:
                    rolling_std = data[value_col].rolling(window=rolling_window).std()
                    upper_band = rolling_mean + 2 * rolling_std
                    lower_band = rolling_mean - 2 * rolling_std

                    ax.fill_between(data[date_col], lower_band, upper_band,
                                   alpha=0.2, color='gray', label='±2σ bands')

        # Add trend line
        if show_trend:
            x_numeric = mdates.date2num(data[date_col])
            z = np.polyfit(x_numeric, data[value_col], 1)
            p = np.poly1d(z)
            ax.plot(data[date_col], p(x_numeric), 'g--', alpha=0.8, label='Trend')

        # Highlight events
        if highlight_events:
            for event_date, label in highlight_events.items():
                ax.axvline(pd.to_datetime(event_date), color='red',
                          linestyle=':', alpha=0.8)
                ax.text(pd.to_datetime(event_date), ax.get_ylim()[1],
                       label, rotation=90, ha='right', va='top')

        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        ax.set_xlabel('Date')
        ax.set_ylabel(value_col.replace('_', ' ').title())
        ax.set_title(kwargs.get('title', 'Time Series Risk Plot'))

        if group_col or rolling_window or show_trend:
            ax.legend()

        plt.tight_layout()
        return fig, ax


_VALUE_TYPES = ("level", "returns")


def compute_drawdown(values, value_type: str = "level") -> pd.DataFrame:
    """Cumulative value, running peak and drawdown for a series.

    Parameters
    ----------
    values : array-like or pd.Series
        Either a positive level series (prices, NAV, portfolio value) or
        simple periodic returns (``0.01`` = +1%), depending on ``value_type``.
        Must already be in time order.
    value_type : {"level", "returns"}, default "level"
        ``"level"`` uses the values as-is; ``"returns"`` compounds them into a
        wealth index starting at 1 via ``(1 + r).cumprod()``.

    Returns
    -------
    pd.DataFrame
        Columns ``cumulative``, ``running_max`` and ``drawdown`` (a fraction
        <= 0, e.g. ``-0.2`` for a 20% drawdown), on the input's index.
    """
    if value_type not in _VALUE_TYPES:
        raise ValueError(
            f"value_type must be one of {_VALUE_TYPES}, got {value_type!r}"
        )
    s = pd.Series(values, dtype=float)
    if s.isna().any() or not np.isfinite(s.to_numpy()).all():
        raise ValueError("values must be finite; drop or fill NaN/inf first")
    if value_type == "returns":
        if (s <= -1).any():
            raise ValueError("returns must be > -1 (a -100% return wipes out the series)")
        cumulative = (1.0 + s).cumprod()
    else:
        if (s <= 0).any():
            raise ValueError(
                "level series must be strictly positive for a percentage drawdown; "
                "pass value_type='returns' for return series"
            )
        cumulative = s
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1.0
    return pd.DataFrame(
        {"cumulative": cumulative, "running_max": running_max, "drawdown": drawdown}
    )


def max_drawdown_period(cumulative) -> tuple[int, int, int | None]:
    """Positions of the peak, trough and recovery of the maximum drawdown.

    Parameters
    ----------
    cumulative : array-like
        Cumulative value series in time order.

    Returns
    -------
    (peak, trough, recovery) : tuple of int positions
        ``peak`` is the last high before the deepest trough, ``trough`` the
        position of the deepest drawdown, and ``recovery`` the first position
        after the trough where the value is back at or above the peak
        (``None`` if it never recovers). With no drawdown at all, all three
        point at position 0 and ``recovery`` is 0.
    """
    c = np.asarray(cumulative, dtype=float)
    if c.size == 0:
        raise ValueError("cumulative must not be empty")
    running_max = np.maximum.accumulate(c)
    dd = c / running_max - 1.0
    trough = int(np.argmin(dd))
    if dd[trough] >= 0:
        return 0, 0, 0
    peak_value = running_max[trough]
    # Last position at or before the trough where the peak value was set.
    peak = int(np.flatnonzero(c[: trough + 1] >= peak_value)[-1])
    after = np.flatnonzero(c[trough + 1 :] >= peak_value)
    recovery = int(trough + 1 + after[0]) if after.size else None
    return peak, trough, recovery


def rolling_var(returns, confidence: float = 0.95, window: int = 252) -> pd.Series:
    """Historical-simulation VaR known *before* each observation.

    The value at position ``t`` is the ``1 - confidence`` quantile of the
    ``window`` returns strictly before ``t``, so comparing ``returns[t]``
    against it is an honest out-of-sample breach test (the current return
    never sets its own threshold). The first ``window`` values are NaN.
    """
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    r = pd.Series(returns, dtype=float)
    return r.rolling(window=window).quantile(1 - confidence).shift(1)


class VaRTimeSeries(TimeSeriesRiskPlot):
    """Value at Risk time series visualization."""

    def plot(
        self,
        data: pd.DataFrame,
        date_col: str,
        returns_col: str,
        confidence_levels: list[float] = [0.95, 0.99],
        window: int = 252,
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Plot VaR time series.

        Parameters
        ----------
        data : pd.DataFrame
            Returns data
        date_col : str
            Date column
        returns_col : str
            Returns column
        confidence_levels : list, default [0.95, 0.99]
            VaR confidence levels
        window : int, default 252
            Rolling window for VaR calculation. VaR on each date uses only the
            ``window`` returns before it (see :func:`rolling_var`), so breaches
            are out-of-sample.
        **kwargs
            Additional arguments

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        fig, ax = self._setup_figure(**kwargs)

        data = data.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col).reset_index(drop=True)

        base_colors = ['red', 'darkred', 'maroon']
        colors = [base_colors[i % len(base_colors)] for i in range(len(confidence_levels))]
        var_by_level = {
            conf_level: rolling_var(data[returns_col], conf_level, window)
            for conf_level in confidence_levels
        }

        for i, conf_level in enumerate(confidence_levels):
            var_values = var_by_level[conf_level]
            label = f'VaR {conf_level:.0%}'

            ax.plot(data[date_col], var_values, color=colors[i],
                   linewidth=2, label=label)

            # Fill area for extreme losses
            ax.fill_between(data[date_col], var_values, ax.get_ylim()[0],
                           alpha=0.1, color=colors[i])

        # Plot actual returns
        ax.scatter(data[date_col], data[returns_col], alpha=0.3, s=10, color='blue')

        # Highlight VaR breaches
        for i, conf_level in enumerate(confidence_levels):
            var_values = var_by_level[conf_level]
            breaches = data[returns_col] < var_values
            if breaches.any():
                breach_dates = data[date_col][breaches]
                breach_returns = data[returns_col][breaches]
                ax.scatter(breach_dates, breach_returns, color=colors[i],
                          s=50, marker='x', label=f'VaR {conf_level:.0%} Breaches')

        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax.set_xlabel('Date')
        ax.set_ylabel('Returns')
        ax.set_title('Value at Risk Time Series')
        ax.legend()

        # Format dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        plt.tight_layout()
        return fig, ax


class DrawdownChart(TimeSeriesRiskPlot):
    """Drawdown analysis visualization."""

    def plot(
        self,
        data: pd.DataFrame,
        date_col: str,
        value_col: str,
        show_underwater: bool = True,
        highlight_max_dd: bool = True,
        value_type: str = "level",
        **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create drawdown chart.

        Parameters
        ----------
        data : pd.DataFrame
            Price or value data
        date_col : str
            Date column
        value_col : str
            Value column: a positive level series (price, NAV, portfolio
            value) or simple periodic returns, per ``value_type``. Rows with a
            missing value are dropped.
        show_underwater : bool, default True
            Whether to show underwater plot
        highlight_max_dd : bool, default True
            Whether to highlight maximum drawdown (peak to recovery, or to the
            end of the data if it has not recovered)
        value_type : {"level", "returns"}, default "level"
            How to read ``value_col``; ``"returns"`` compounds the returns into
            a wealth index starting at 1. See :func:`compute_drawdown`.
        **kwargs
            Additional arguments (``figsize``, ``title``)

        Returns
        -------
        fig, (ax_value, ax_underwater) when ``show_underwater`` else fig, ax
        """
        self._validate_data(data, [date_col, value_col])
        data = data.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.dropna(subset=[value_col]).sort_values(date_col).reset_index(drop=True)
        if data.empty:
            raise ValueError(f"no non-missing values in column '{value_col}'")
        dd = compute_drawdown(data[value_col], value_type=value_type)
        cumulative = dd["cumulative"]
        running_max = dd["running_max"]
        drawdown = dd["drawdown"]

        if show_underwater:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=kwargs.get('figsize', (12, 10)),
                                          sharex=True, gridspec_kw={'height_ratios': [2, 1]})
        else:
            fig, ax1 = plt.subplots(figsize=kwargs.get('figsize', (12, 6)))

        # Main price chart
        ax1.plot(data[date_col], cumulative, 'b-', linewidth=2, label='Cumulative Value')
        ax1.plot(data[date_col], running_max, 'g--', alpha=0.7, label='Running Maximum')

        # Highlight maximum drawdown period
        if highlight_max_dd:
            peak, trough, recovery = max_drawdown_period(cumulative)
            if trough > peak:
                end = recovery if recovery is not None else len(data) - 1
                ax1.axvspan(data[date_col].iloc[peak],
                           data[date_col].iloc[end],
                           alpha=0.2, color='red', label='Max Drawdown Period')

        ax1.set_ylabel('Cumulative Value')
        ax1.set_title(kwargs.get('title', 'Drawdown Analysis'))
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Underwater plot
        if show_underwater:
            ax2.fill_between(data[date_col], drawdown * 100, 0,
                            color='red', alpha=0.7)
            ax2.set_ylabel('Drawdown (%)')
            ax2.set_xlabel('Date')
            ax2.grid(True, alpha=0.3)

            # Add statistics
            max_dd = drawdown.min() * 100
            avg_dd = drawdown[drawdown < 0].mean() * 100 if (drawdown < 0).any() else 0

            stats_text = f'Max DD: {max_dd:.1f}%\nAvg DD: {avg_dd:.1f}%'
            ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # Format dates
        bottom_ax = ax2 if show_underwater else ax1
        bottom_ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(bottom_ax.xaxis.get_majorticklabels(), rotation=45)

        plt.tight_layout()
        if show_underwater:
            return fig, (ax1, ax2)
        return fig, ax1


def rolling_risk_metrics(
    data: pd.DataFrame,
    date_col: str,
    returns_col: str,
    window: int = 252,
    **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot rolling risk metrics.

    Parameters
    ----------
    data : pd.DataFrame
        Returns data
    date_col : str
        Date column
    returns_col : str
        Returns column
    window : int, default 252
        Rolling window size
    **kwargs
        Additional arguments

    Returns
    -------
    fig, ax : matplotlib Figure and Axes (2x2 subplot)
    """
    fig, axes = plt.subplots(2, 2, figsize=kwargs.get('figsize', (15, 10)))
    fig.suptitle(f'Rolling Risk Metrics ({window}-day window)', fontsize=14)

    data = data.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.sort_values(date_col)

    # Rolling volatility
    rolling_vol = data[returns_col].rolling(window=window).std() * np.sqrt(252) * 100
    axes[0, 0].plot(data[date_col], rolling_vol, 'b-', linewidth=2)
    axes[0, 0].set_title('Rolling Volatility (%)')
    axes[0, 0].grid(True, alpha=0.3)

    # Rolling Sharpe ratio (assuming 0% risk-free rate)
    rolling_sharpe = (data[returns_col].rolling(window=window).mean() /
                     data[returns_col].rolling(window=window).std()) * np.sqrt(252)
    axes[0, 1].plot(data[date_col], rolling_sharpe, 'g-', linewidth=2)
    axes[0, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0, 1].set_title('Rolling Sharpe Ratio')
    axes[0, 1].grid(True, alpha=0.3)

    # Rolling VaR 95%
    rolling_var = data[returns_col].rolling(window=window).quantile(0.05) * 100
    axes[1, 0].plot(data[date_col], rolling_var, 'r-', linewidth=2)
    axes[1, 0].set_title('Rolling VaR 95% (%)')
    axes[1, 0].grid(True, alpha=0.3)

    # Rolling skewness
    rolling_skew = data[returns_col].rolling(window=window).skew()
    axes[1, 1].plot(data[date_col], rolling_skew, 'purple', linewidth=2)
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 1].set_title('Rolling Skewness')
    axes[1, 1].grid(True, alpha=0.3)

    # Format all x-axes
    for ax in axes.flat:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    return fig, axes