"""Surface plots for risk analysis."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from scipy.interpolate import griddata

from ..base import RiskVisualization

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    go = None


SURFACE_TYPES = ('contour', 'contourf', 'surface', 'wireframe')
INTERPOLATION_METHODS = ('linear', 'cubic', 'nearest')


def _prepare_points(data, x_col, y_col, z_col):
    """Validate columns and return finite float arrays ``(x, y, z)``.

    Rows where any of the three values is missing or non-finite are dropped
    with a ``UserWarning`` that reports how many were removed.
    """
    missing = [c for c in [x_col, y_col, z_col] if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    arrays = []
    for col in (x_col, y_col, z_col):
        try:
            arrays.append(np.asarray(pd.to_numeric(data[col]), dtype=float))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Column {col!r} must be numeric to plot a surface"
            ) from exc
    x, y, z = arrays

    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    n_dropped = int((~finite).sum())
    if n_dropped:
        warnings.warn(
            f"Dropped {n_dropped} of {finite.size} rows with missing or "
            f"non-finite values in {[x_col, y_col, z_col]}",
            UserWarning,
            stacklevel=3,
        )
    x, y, z = x[finite], y[finite], z[finite]
    if x.size == 0:
        raise ValueError("No finite data points to plot")
    return x, y, z


def _axis_range(values):
    """Grid range for one axis, widened when all values coincide.

    ``np.linspace(v, v, n)`` gives a zero-width grid on which contours and
    surfaces are meaningless (and matplotlib draws an empty, singular axis),
    so a constant axis is padded symmetrically around its value.
    """
    lo, hi = float(values.min()), float(values.max())
    if hi > lo:
        return lo, hi
    pad = 0.5 if lo == 0 else abs(lo) * 0.05
    return lo - pad, hi + pad


def _validate_resolution(grid_resolution):
    if isinstance(grid_resolution, (bool, np.bool_)) or not isinstance(
        grid_resolution, (int, np.integer)
    ):
        raise TypeError(
            f"grid_resolution must be an integer, got {type(grid_resolution).__name__}"
        )
    if grid_resolution < 2:
        raise ValueError(f"grid_resolution must be at least 2, got {grid_resolution}")
    return int(grid_resolution)


class SurfaceRiskPlot(RiskVisualization):
    """Surface plot for risk landscapes."""

    def __init__(self, config=None):
        super().__init__(config)
        self.surface_data = None

    def plot(self, data, x_col, y_col, z_col, surface_type='contour',
             grid_resolution=50, interpolation_method='linear', levels=20,
             extrapolate=False, **kwargs):
        """Create a surface plot from scattered ``(x, y, z)`` points.

        Parameters
        ----------
        data : pandas.DataFrame
            Source data containing ``x_col``, ``y_col`` and ``z_col``.
        surface_type : {'contour', 'contourf', 'surface', 'wireframe'}
            Kind of plot. ``'surface'`` and ``'wireframe'`` use 3D axes.
        grid_resolution : int
            Number of grid points per axis (at least 2).
        interpolation_method : {'linear', 'cubic', 'nearest'}
            Method passed to :func:`scipy.interpolate.griddata`. Linear and
            cubic fall back to nearest-neighbour for degenerate (collinear or
            duplicate) point sets.
        levels : int or sequence of float
            Contour levels for the 2D plot types.
        extrapolate : bool
            Fill grid cells outside the convex hull of the data (left as NaN
            by linear/cubic interpolation) with nearest-neighbour values.
        x_label, y_label, z_label, title, figsize :
            Optional labelling and figure-size overrides.

        Returns
        -------
        fig, ax
        """
        if surface_type not in SURFACE_TYPES:
            raise ValueError(
                f"surface_type must be one of {SURFACE_TYPES}, got {surface_type!r}"
            )
        x, y, z = _prepare_points(data, x_col, y_col, z_col)
        xi_grid, yi_grid, zi_grid = self._build_grid(
            x, y, z, grid_resolution, interpolation_method, extrapolate
        )
        self.surface_data = {'x_grid': xi_grid, 'y_grid': yi_grid, 'z_grid': zi_grid}

        if surface_type in ('surface', 'wireframe'):
            fig = plt.figure(figsize=kwargs.get('figsize', self.config.figsize),
                             dpi=self.config.dpi)
            ax = fig.add_subplot(111, projection='3d')
            self.fig, self.ax = fig, ax

            if surface_type == 'surface':
                surf = ax.plot_surface(xi_grid, yi_grid, zi_grid,
                                       cmap=self.config.colormap,
                                       alpha=self.config.alpha)
                fig.colorbar(surf, ax=ax, shrink=0.5)
            else:
                ax.plot_wireframe(xi_grid, yi_grid, zi_grid, alpha=self.config.alpha)

            ax.set_xlabel(kwargs.get('x_label', x_col))
            ax.set_ylabel(kwargs.get('y_label', y_col))
            ax.set_zlabel(kwargs.get('z_label', z_col))
        else:
            fig, ax = self._setup_figure(**kwargs)

            if surface_type == 'contour':
                contour = ax.contour(xi_grid, yi_grid, zi_grid, levels=levels,
                                     cmap=self.config.colormap)
                ax.clabel(contour, inline=True, fontsize=8)
            else:  # contourf
                contour = ax.contourf(xi_grid, yi_grid, zi_grid, levels=levels,
                                      cmap=self.config.colormap)
                cbar = fig.colorbar(contour, ax=ax)
                cbar.set_label(kwargs.get('z_label', z_col))

            ax.set_xlabel(kwargs.get('x_label', x_col))
            ax.set_ylabel(kwargs.get('y_label', y_col))

        ax.set_title(kwargs.get('title', 'Risk Surface'))
        return fig, ax

    def _build_grid(self, x, y, z, grid_resolution, method, extrapolate):
        """Regular grid covering the data, with interpolated z values."""
        grid_resolution = _validate_resolution(grid_resolution)
        if method not in INTERPOLATION_METHODS:
            raise ValueError(
                f"interpolation_method must be one of {INTERPOLATION_METHODS}, "
                f"got {method!r}"
            )
        xi = np.linspace(*_axis_range(x), grid_resolution)
        yi = np.linspace(*_axis_range(y), grid_resolution)
        xi_grid, yi_grid = np.meshgrid(xi, yi)
        zi_grid = self._interpolate_grid(x, y, z, xi_grid, yi_grid, method=method)
        if extrapolate:
            outside = ~np.isfinite(zi_grid)
            if outside.any():
                nearest = griddata((x, y), z, (xi_grid, yi_grid), method='nearest')
                zi_grid = np.where(outside, nearest, zi_grid)
        return xi_grid, yi_grid, zi_grid

    @staticmethod
    def _interpolate_grid(x, y, z, xi_grid, yi_grid, method='linear'):
        """Interpolate scattered points onto a grid, robust to degenerate input.

        Linear and cubic interpolation need a valid Delaunay triangulation,
        which fails for collinear, duplicate or near-degenerate point sets. In
        those cases we fall back to nearest-neighbour interpolation so the
        surface still renders.
        """
        from scipy.spatial import QhullError

        grid = None
        if method != 'nearest':
            try:
                grid = griddata((x, y), z, (xi_grid, yi_grid), method=method)
            except (QhullError, ValueError):
                grid = None
        if grid is None or not np.any(np.isfinite(grid)):
            grid = griddata((x, y), z, (xi_grid, yi_grid), method='nearest')
        return grid

    def plot_interactive(self, data, x_col, y_col, z_col, grid_resolution=50,
                         interpolation_method='linear', extrapolate=False,
                         **kwargs):
        """Interactive plotly surface.

        Uses the same input cleaning and interpolation as :meth:`plot` (NaN
        rows dropped, degenerate point sets handled, ``grid_resolution`` and
        ``interpolation_method`` honoured) and records ``surface_data`` so
        :meth:`get_metrics` works afterwards.
        """
        if not HAS_PLOTLY:
            raise ImportError("Plotly required. Install with: pip install plotly")

        x, y, z = _prepare_points(data, x_col, y_col, z_col)
        xi_grid, yi_grid, zi_grid = self._build_grid(
            x, y, z, grid_resolution, interpolation_method, extrapolate
        )
        self.surface_data = {'x_grid': xi_grid, 'y_grid': yi_grid, 'z_grid': zi_grid}

        z_label = kwargs.get('z_label', z_col)
        fig = go.Figure(data=[go.Surface(
            x=xi_grid, y=yi_grid, z=zi_grid,
            colorbar=dict(title=dict(text=str(z_label))),
        )])
        fig.update_layout(
            title=kwargs.get('title', 'Interactive Surface'),
            scene=dict(
                xaxis_title=str(kwargs.get('x_label', x_col)),
                yaxis_title=str(kwargs.get('y_label', y_col)),
                zaxis_title=str(z_label),
            ),
        )
        return fig

    def _finite_surface(self):
        if self.surface_data is None:
            raise ValueError("No surface data available. Call plot() first.")
        zi = np.asarray(self.surface_data['z_grid'], dtype=float)
        zi = zi[np.isfinite(zi)]
        if zi.size == 0:
            raise ValueError("Surface grid contains no finite values")
        return zi

    def get_metrics(self):
        """Get surface metrics."""
        zi = self._finite_surface()
        return {
            'mean': np.mean(zi),
            'std': np.std(zi),
            'min': np.min(zi),
            'max': np.max(zi)
        }

    def calculate_surface_metrics(self):
        """Calculate surface metrics."""
        zi = self._finite_surface()
        return {
            'surface_mean': np.mean(zi),
            'surface_std': np.std(zi),
            'surface_min': np.min(zi),
            'surface_max': np.max(zi),
            'surface_range': np.max(zi) - np.min(zi)
        }


class CorrelationSurface(SurfaceRiskPlot):
    """Correlation surface visualization."""

    def plot_correlation_surface(self, corr_matrix, **kwargs):
        """Plot a correlation matrix as a 3D surface.

        The colour scale is fixed to [-1, 1] so that zero correlation is always
        the neutral midpoint and figures are comparable across matrices.
        Accepts a DataFrame or a square 2D array.
        """
        if not HAS_PLOTLY:
            raise ImportError("Plotly required for correlation surface")

        if not isinstance(corr_matrix, pd.DataFrame):
            corr_matrix = pd.DataFrame(np.asarray(corr_matrix, dtype=float))
        if corr_matrix.ndim != 2 or corr_matrix.shape[0] != corr_matrix.shape[1]:
            raise ValueError(
                f"corr_matrix must be square, got shape {corr_matrix.shape}"
            )

        x = np.arange(len(corr_matrix.columns))
        y = np.arange(len(corr_matrix.index))
        x_grid, y_grid = np.meshgrid(x, y)

        # ``zmid`` is not a valid go.Surface property (it raised ValueError);
        # surfaces use the c-axis (cmin/cmax/cmid) for colour scaling.
        fig = go.Figure(data=[go.Surface(
            x=x_grid, y=y_grid, z=corr_matrix.to_numpy(dtype=float),
            colorscale='RdBu', cmin=-1, cmax=1,
            colorbar=dict(title=dict(text='Correlation')),
        )])

        fig.update_layout(
            title=kwargs.get('title', 'Correlation Surface'),
            scene=dict(
                xaxis=dict(tickvals=x, ticktext=[str(c) for c in corr_matrix.columns]),
                yaxis=dict(tickvals=y, ticktext=[str(i) for i in corr_matrix.index]),
                zaxis=dict(title=dict(text='Correlation'), range=[-1, 1]),
            )
        )
        return fig


def risk_landscape(data, x_col, y_col, risk_col, **kwargs):
    """Risk landscape plot."""
    plot = SurfaceRiskPlot()
    return plot.plot(data, x_col, y_col, risk_col, surface_type='contourf', **kwargs)


def _asset_risk_return(returns, periods_per_year):
    """Per-asset (volatility, mean return) from a table of period returns."""
    if isinstance(returns, pd.Series):
        frame = returns.to_frame(name=returns.name if returns.name is not None else 0)
    else:
        frame = pd.DataFrame(returns)
    try:
        frame = frame.apply(pd.to_numeric)
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must contain numeric asset returns") from exc
    frame = frame.replace([np.inf, -np.inf], np.nan)

    mu = frame.mean(skipna=True)
    sigma = frame.std(ddof=1, skipna=True)
    if periods_per_year is not None:
        if periods_per_year <= 0:
            raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")
        mu = mu * periods_per_year
        sigma = sigma * np.sqrt(periods_per_year)

    usable = np.isfinite(mu) & np.isfinite(sigma) & (sigma > 0)
    if not usable.all():
        dropped = [str(c) for c in frame.columns[~usable.to_numpy()]]
        warnings.warn(
            f"Ignoring assets with fewer than two finite returns or zero "
            f"volatility: {dropped}",
            UserWarning,
            stacklevel=3,
        )
    if not usable.any():
        raise ValueError("returns contain no asset with a usable volatility estimate")
    return sigma[usable], mu[usable]


def _padded_range(values, pad_fraction=0.1):
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo
    pad = span * pad_fraction if span > 0 else max(abs(lo) * pad_fraction, 1e-3)
    return lo - pad, hi + pad


def _validate_range(name, value):
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a (low, high) pair of numbers") from exc
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
        raise ValueError(f"{name} must satisfy low < high, got {value!r}")
    return lo, hi


def portfolio_optimization_surface(returns=None, risk_range=None, return_range=None,
                                   risk_free_rate=0.02, periods_per_year=None,
                                   grid_resolution=50, **kwargs):
    """Sharpe-ratio surface over a (risk, return) grid, with assets overlaid.

    Parameters
    ----------
    returns : DataFrame, Series, array-like or None
        Per-period asset returns, one column per asset. When given, each
        asset is drawn as a labelled marker at its (volatility, mean return,
        Sharpe ratio) and, unless set explicitly, ``risk_range`` and
        ``return_range`` are chosen to cover the assets. ``None`` draws only
        the surface over the given (or default) ranges.
    risk_range, return_range : (low, high), optional
        Grid ranges for volatility and expected return. Default to the
        assets' range (padded by 10%) or, without ``returns``, to
        ``(0.05, 0.25)`` and ``(0.02, 0.15)``. ``risk_range`` must be
        strictly positive.
    risk_free_rate : float
        Rate subtracted from returns in the Sharpe ratio, in the same units
        as the (possibly annualised) returns.
    periods_per_year : int, optional
        Annualise asset statistics (mean x n, volatility x sqrt(n)), e.g.
        252 for daily returns. ``None`` uses the returns' own frequency.
    grid_resolution : int
        Grid points per axis.
    title : str, optional
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if not HAS_PLOTLY:
        raise ImportError("Plotly required. Install with: pip install plotly")
    grid_resolution = _validate_resolution(grid_resolution)

    asset_sigma = asset_mu = None
    if returns is not None:
        asset_sigma, asset_mu = _asset_risk_return(returns, periods_per_year)

    if risk_range is None:
        if asset_sigma is not None:
            lo, hi = _padded_range(asset_sigma.to_numpy())
            # Volatility is the Sharpe denominator: keep the grid strictly positive.
            risk_range = (max(lo, float(asset_sigma.min()) * 0.5), hi)
        else:
            risk_range = (0.05, 0.25)
    if return_range is None:
        return_range = (
            _padded_range(asset_mu.to_numpy()) if asset_mu is not None else (0.02, 0.15)
        )
    risk_lo, risk_hi = _validate_range('risk_range', risk_range)
    ret_lo, ret_hi = _validate_range('return_range', return_range)
    if risk_lo <= 0:
        raise ValueError(
            f"risk_range must be strictly positive (Sharpe ratio divides by risk), "
            f"got {risk_range!r}"
        )

    risks = np.linspace(risk_lo, risk_hi, grid_resolution)
    target_returns = np.linspace(ret_lo, ret_hi, grid_resolution)
    risk_grid, return_grid = np.meshgrid(risks, target_returns)
    sharpe_grid = (return_grid - risk_free_rate) / risk_grid

    traces = [go.Surface(
        x=risk_grid, y=return_grid, z=sharpe_grid,
        colorbar=dict(title=dict(text='Sharpe ratio')), name='Sharpe ratio',
    )]
    if asset_sigma is not None:
        asset_sharpe = (asset_mu - risk_free_rate) / asset_sigma
        traces.append(go.Scatter3d(
            x=asset_sigma.to_numpy(), y=asset_mu.to_numpy(),
            z=asset_sharpe.to_numpy(),
            mode='markers+text', text=[str(c) for c in asset_sigma.index],
            marker=dict(size=5, color='black'), name='Assets',
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=kwargs.get('title', 'Portfolio Optimization Surface'),
        scene=dict(xaxis_title='Risk (volatility)', yaxis_title='Expected return',
                   zaxis_title='Sharpe ratio'),
    )
    return fig
