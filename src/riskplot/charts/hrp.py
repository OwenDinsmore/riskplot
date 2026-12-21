"""Hierarchical risk parity (HRP) and correlation clustering.

Implements López de Prado's (2016) hierarchical risk parity allocation:

1. **Tree clustering** — assets are clustered on the correlation distance
   ``d_ij = sqrt((1 - rho_ij) / 2)`` with an agglomerative linkage.
2. **Quasi-diagonalisation** — the covariance matrix is re-ordered by the
   dendrogram's leaf order so that similar assets sit next to each other.
3. **Recursive bisection** — the ordered list is split in halves, and capital
   is divided between the halves in inverse proportion to each half's
   variance (each half held at inverse-variance weights), down to single
   assets.

HRP needs no matrix inversion, so it stays well defined when the covariance
matrix is singular or badly conditioned — the case where mean-variance
minimum-variance weights become unstable.

Functions
---------
hrp_weights
    Compute HRP weights and keep the clustering for plotting.
inverse_variance_weights, min_variance_weights
    Baseline allocations to compare HRP against.
allocation_summary
    Volatility, diversification ratio, effective number of bets and risk
    concentration for several weight vectors on one covariance matrix.
hrp_dendrogram, quasi_diagonal_heatmap, allocation_comparison_plot, hrp_dashboard
    Charts.

All computations use numpy/scipy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import squareform

__all__ = [
    "HRPResult",
    "correlation_distance",
    "hrp_weights",
    "inverse_variance_weights",
    "min_variance_weights",
    "allocation_summary",
    "hrp_dendrogram",
    "quasi_diagonal_heatmap",
    "allocation_comparison_plot",
    "hrp_dashboard",
]

_LINKAGES = ("single", "complete", "average", "ward")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def _as_cov(
    returns: pd.DataFrame | None = None, cov: pd.DataFrame | np.ndarray | None = None
) -> pd.DataFrame:
    """Return a validated labelled covariance matrix from returns or a cov."""
    if (returns is None) == (cov is None):
        raise ValueError("pass exactly one of `returns` or `cov`")

    if returns is not None:
        if not isinstance(returns, pd.DataFrame):
            returns = pd.DataFrame(np.asarray(returns, dtype=float))
        if returns.columns.duplicated().any():
            raise ValueError("returns has duplicate column names")
        data = returns.apply(pd.to_numeric, errors="coerce").astype(float)
        data = data.replace([np.inf, -np.inf], np.nan).dropna(how="any")
        if len(data) < 3:
            raise ValueError(
                "need at least 3 rows of returns with no missing values "
                f"(got {len(data)} complete rows)"
            )
        out = data.cov()
    else:
        if isinstance(cov, pd.DataFrame):
            out = cov.astype(float)
            if list(out.index) != list(out.columns):
                raise ValueError("cov index and columns must hold the same labels")
        else:
            arr = np.asarray(cov, dtype=float)
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(
                    f"cov must be a 2-D square matrix, got shape {arr.shape}"
                )
            out = pd.DataFrame(arr)
            out.columns = out.index
        if out.shape[0] != out.shape[1]:
            raise ValueError(f"cov must be square, got shape {out.shape}")
        if out.columns.duplicated().any():
            raise ValueError("cov has duplicate labels")
        values = out.to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("cov contains NaN or infinite values")
        if not np.allclose(values, values.T, rtol=1e-8, atol=1e-12):
            raise ValueError("cov must be symmetric")

    if out.shape[0] == 0:
        raise ValueError("no assets")
    var = np.diag(out.to_numpy())
    bad = [str(c) for c, v in zip(out.columns, var) if not v > 0]
    if bad:
        raise ValueError(f"assets with zero or negative variance: {', '.join(bad)}")
    return out


def _cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
    sd = np.sqrt(np.diag(cov.to_numpy()))
    corr = cov.to_numpy() / np.outer(sd, sd)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=cov.index, columns=cov.columns)


def correlation_distance(corr: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Correlation distance ``sqrt((1 - rho) / 2)``, a proper metric in [0, 1].

    Perfectly correlated assets are at distance 0, uncorrelated at ``0.707``
    and perfectly anti-correlated at 1.
    """
    rho = np.clip(np.asarray(corr, dtype=float), -1.0, 1.0)
    dist = np.sqrt(np.clip((1.0 - rho) / 2.0, 0.0, None))
    np.fill_diagonal(dist, 0.0)
    return dist


# --------------------------------------------------------------------------
# Allocation
# --------------------------------------------------------------------------


@dataclass
class HRPResult:
    """Output of :func:`hrp_weights`.

    Attributes
    ----------
    weights : pd.Series
        HRP weights indexed by asset (input order), summing to one, all >= 0.
    order : list
        Asset labels in quasi-diagonal (dendrogram leaf) order.
    linkage : np.ndarray
        SciPy linkage matrix of the correlation-distance clustering.
    cov, corr : pd.DataFrame
        Covariance and correlation matrices in input order.
    method : str
        Linkage method used.
    """

    weights: pd.Series
    order: list
    linkage: np.ndarray
    cov: pd.DataFrame
    corr: pd.DataFrame
    method: str

    @property
    def ordered_corr(self) -> pd.DataFrame:
        """Correlation matrix re-ordered to the quasi-diagonal order."""
        return self.corr.loc[self.order, self.order]

    def clusters(self, n_clusters: int) -> pd.Series:
        """Flat cluster label per asset after cutting the tree into
        ``n_clusters`` groups (labels numbered in quasi-diagonal order)."""
        n = len(self.order)
        if n == 1:
            return pd.Series([1], index=self.cov.index, name="cluster")
        if not 1 <= n_clusters <= n:
            raise ValueError(f"n_clusters must be between 1 and {n}")
        raw = sch.fcluster(self.linkage, t=n_clusters, criterion="maxclust")
        raw = pd.Series(raw, index=self.cov.index)
        # Renumber clusters in the order they first appear along the leaves.
        relabel: dict[int, int] = {}
        for asset in self.order:
            relabel.setdefault(int(raw[asset]), len(relabel) + 1)
        return raw.map(relabel).rename("cluster")


def _cluster_variance(cov: np.ndarray, idx: Sequence[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def _recursive_bisection(cov: np.ndarray, order: Sequence[int]) -> np.ndarray:
    w = np.ones(cov.shape[0])
    stack = [list(order)]
    while stack:
        items = stack.pop()
        if len(items) <= 1:
            continue
        half = len(items) // 2
        left, right = items[:half], items[half:]
        v_left = _cluster_variance(cov, left)
        v_right = _cluster_variance(cov, right)
        total = v_left + v_right
        alpha = 0.5 if total <= 0 else 1.0 - v_left / total
        w[left] *= alpha
        w[right] *= 1.0 - alpha
        stack.extend([left, right])
    return w


def hrp_weights(
    returns: pd.DataFrame | None = None,
    *,
    cov: pd.DataFrame | np.ndarray | None = None,
    method: str = "single",
    optimal_ordering: bool = False,
) -> HRPResult:
    """Hierarchical risk parity weights (López de Prado, 2016).

    Parameters
    ----------
    returns : pd.DataFrame, optional
        Periodic asset returns (rows = periods, columns = assets).  Rows with
        any missing value are dropped so the covariance stays positive
        semi-definite.
    cov : DataFrame or array, optional
        A covariance matrix instead of returns (pass exactly one).
    method : {"single", "complete", "average", "ward"}, default "single"
        Linkage method.  ``"single"`` is the original paper's choice; it can
        chain, and ``"average"`` or ``"ward"`` often give more balanced trees.
    optimal_ordering : bool, default False
        Reorder leaves so adjacent leaves are as similar as possible (SciPy's
        optimal leaf ordering).  Changes the bisection and hence the weights.

    Returns
    -------
    HRPResult
    """
    if method not in _LINKAGES:
        raise ValueError(f"method must be one of {_LINKAGES}, got {method!r}")
    cov_df = _as_cov(returns, cov)
    corr = _cov_to_corr(cov_df)
    labels = list(cov_df.columns)
    n = len(labels)

    if n == 1:
        weights = pd.Series([1.0], index=cov_df.columns, name="hrp")
        return HRPResult(weights, labels, np.empty((0, 4)), cov_df, corr, method)

    dist = correlation_distance(corr)
    condensed = squareform(dist, checks=False)
    link = sch.linkage(condensed, method=method, optimal_ordering=optimal_ordering)
    leaves = sch.leaves_list(link).tolist()

    w = _recursive_bisection(cov_df.to_numpy(), leaves)
    weights = pd.Series(w / w.sum(), index=cov_df.columns, name="hrp")
    return HRPResult(weights, [labels[i] for i in leaves], link, cov_df, corr, method)


def inverse_variance_weights(
    returns: pd.DataFrame | None = None, *, cov=None
) -> pd.Series:
    """Weights proportional to ``1 / variance`` (ignores correlations)."""
    cov_df = _as_cov(returns, cov)
    ivp = 1.0 / np.diag(cov_df.to_numpy())
    return pd.Series(ivp / ivp.sum(), index=cov_df.columns, name="inverse_variance")


def min_variance_weights(
    returns: pd.DataFrame | None = None, *, cov=None, rcond: float = 1e-12
) -> pd.Series:
    """Unconstrained global minimum-variance weights ``S^-1 1 / 1' S^-1 1``.

    Weights may be negative (shorts).  A singular covariance matrix is
    handled with a pseudo-inverse; expect extreme weights when the matrix is
    badly conditioned — the instability HRP is designed to avoid.
    """
    cov_df = _as_cov(returns, cov)
    inv = np.linalg.pinv(cov_df.to_numpy(), rcond=rcond)
    raw = inv @ np.ones(len(cov_df))
    denom = raw.sum()
    if abs(denom) < 1e-300:
        raise ValueError("minimum-variance weights are undefined (1' S^-1 1 = 0)")
    return pd.Series(raw / denom, index=cov_df.columns, name="min_variance")


def _equal_weights(cov_df: pd.DataFrame) -> pd.Series:
    n = len(cov_df)
    return pd.Series(np.full(n, 1.0 / n), index=cov_df.columns, name="equal")


def allocation_summary(
    weights: Mapping[str, pd.Series] | pd.DataFrame,
    *,
    returns: pd.DataFrame | None = None,
    cov=None,
    periods_per_year: float | None = None,
) -> pd.DataFrame:
    """Risk profile of several allocations on one covariance matrix.

    Parameters
    ----------
    weights : mapping of name -> Series, or DataFrame (columns = allocations)
        Weight vectors indexed by asset.  Missing assets count as zero weight;
        assets not in the covariance matrix raise.
    returns, cov
        The covariance to evaluate on (pass exactly one).  Passing
        out-of-sample returns gives realised risk of in-sample weights.
    periods_per_year : float, optional
        Annualise volatility by ``sqrt(periods_per_year)``.

    Returns
    -------
    pd.DataFrame
        One row per allocation with ``volatility``, ``diversification_ratio``
        (weighted average vol / portfolio vol), ``effective_n`` (``1/sum w^2``),
        ``max_weight``, ``gross_leverage`` (``sum |w|``) and
        ``risk_effective_n`` (``1/sum c^2`` where ``c`` are percentage risk
        contributions; ``NaN`` when any contribution is negative).
    """
    cov_df = _as_cov(returns, cov)
    if isinstance(weights, pd.DataFrame):
        weights = {c: weights[c] for c in weights.columns}
    if not weights:
        raise ValueError("weights is empty")
    s = cov_df.to_numpy()
    sd = np.sqrt(np.diag(s))
    scale = np.sqrt(periods_per_year) if periods_per_year else 1.0

    rows = {}
    for name, w in weights.items():
        w = pd.Series(w, dtype=float)
        unknown = set(w.index) - set(cov_df.columns)
        if unknown:
            raise ValueError(
                f"{name}: assets not in the covariance matrix: {sorted(map(str, unknown))}"
            )
        w = w.reindex(cov_df.columns).fillna(0.0).to_numpy()
        var = float(w @ s @ w)
        vol = np.sqrt(max(var, 0.0))
        contrib = w * (s @ w) / var if var > 0 else np.full_like(w, np.nan)
        rows[name] = {
            "volatility": vol * scale,
            "diversification_ratio": float(np.abs(w) @ sd) / vol if vol > 0 else np.nan,
            "effective_n": 1.0 / float(np.sum(w**2)) if np.any(w) else np.nan,
            "max_weight": float(np.max(np.abs(w))),
            "gross_leverage": float(np.sum(np.abs(w))),
            "risk_effective_n": (
                1.0 / float(np.sum(contrib**2))
                if np.all(np.isfinite(contrib)) and np.all(contrib >= -1e-12)
                else np.nan
            ),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------


def _get_ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def hrp_dendrogram(
    result: HRPResult,
    *,
    ax: plt.Axes | None = None,
    n_clusters: int | None = None,
    orientation: str = "top",
    figsize: tuple[float, float] = (10, 5),
    title: str | None = "Correlation clustering",
) -> tuple[plt.Figure, plt.Axes]:
    """Dendrogram of the correlation-distance clustering.

    With ``n_clusters`` the tree is coloured by the flat clusters obtained by
    cutting it into that many groups, and the cut height is drawn.
    """
    if len(result.order) < 2:
        raise ValueError("a dendrogram needs at least two assets")
    fig, ax = _get_ax(ax, figsize)
    labels = [str(c) for c in result.cov.columns]
    kwargs = {}
    cut = None
    if n_clusters is not None:
        n = len(labels)
        if not 1 <= n_clusters <= n:
            raise ValueError(f"n_clusters must be between 1 and {n}")
        heights = np.sort(result.linkage[:, 2])
        # Cut between the merges that leave n_clusters groups.
        if n_clusters == 1:
            cut = heights[-1] * 1.02
        elif n_clusters == n:
            cut = heights[0] / 2.0
        else:
            lo, hi = heights[n - n_clusters - 1], heights[n - n_clusters]
            cut = (lo + hi) / 2.0
        kwargs["color_threshold"] = cut
    sch.dendrogram(
        result.linkage,
        labels=labels,
        ax=ax,
        orientation=orientation,
        above_threshold_color="0.5",
        **kwargs,
    )
    if cut is not None:
        if orientation in ("top", "bottom"):
            ax.axhline(cut, color="0.3", ls="--", lw=1)
        else:
            ax.axvline(cut, color="0.3", ls="--", lw=1)
    dist_label = "correlation distance  sqrt((1 - rho) / 2)"
    if orientation in ("top", "bottom"):
        ax.set_ylabel(dist_label)
    else:
        ax.set_xlabel(dist_label)
    if title:
        ax.set_title(f"{title} ({result.method} linkage)")
    return fig, ax


def quasi_diagonal_heatmap(
    result: HRPResult,
    *,
    show_original: bool = True,
    cmap: str = "RdBu_r",
    annot: bool | None = None,
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Correlation matrix before and after quasi-diagonalisation.

    Clustered blocks of correlated assets appear along the diagonal of the
    re-ordered matrix.  Returns the figure and an array of axes.
    """
    panels = [("Quasi-diagonal order", result.ordered_corr)]
    if show_original:
        panels.insert(0, ("Input order", result.corr))
    n = len(result.order)
    if annot is None:
        annot = n <= 12
    if figsize is None:
        side = min(max(4.0, 0.45 * n + 2.0), 9.0)
        figsize = (side * len(panels) + 1.0, side)
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, squeeze=False)
    axes = axes[0]
    im = None
    for ax, (name, mat) in zip(axes, panels):
        im = ax.imshow(mat.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
        ticks = np.arange(n)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(c) for c in mat.columns], rotation=90)
        ax.set_yticklabels([str(c) for c in mat.index])
        ax.set_title(name)
        if annot:
            vals = mat.to_numpy()
            for i in range(n):
                for j in range(n):
                    ax.text(
                        j,
                        i,
                        f"{vals[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if abs(vals[i, j]) > 0.6 else "black",
                    )
    fig.colorbar(im, ax=list(axes), shrink=0.8, label="correlation")
    return fig, axes


def allocation_comparison_plot(
    result: HRPResult,
    *,
    others: Mapping[str, pd.Series] | None = None,
    include_baselines: bool = True,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (10, 5),
    title: str | None = "Allocation comparison",
) -> tuple[plt.Figure, plt.Axes]:
    """Grouped bars of HRP weights next to baseline allocations.

    Assets are shown in quasi-diagonal order so clusters sit together.  By
    default the baselines are equal weight and inverse variance; pass extra
    weight vectors through ``others`` (e.g. ``min_variance_weights``).
    """
    fig, ax = _get_ax(ax, figsize)
    series = {"HRP": result.weights}
    if include_baselines:
        series["Inverse variance"] = inverse_variance_weights(cov=result.cov)
        series["Equal weight"] = _equal_weights(result.cov)
    for name, w in (others or {}).items():
        series[name] = pd.Series(w, dtype=float)
    frame = pd.DataFrame(
        {k: v.reindex(result.order).fillna(0.0) for k, v in series.items()}
    )
    n_assets, n_series = frame.shape
    width = 0.8 / n_series
    x = np.arange(n_assets)
    for k, col in enumerate(frame.columns):
        ax.bar(x + (k - (n_series - 1) / 2) * width, frame[col], width, label=col)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in frame.index], rotation=45, ha="right")
    ax.set_ylabel("weight")
    ax.legend(frameon=False)
    if title:
        ax.set_title(title)
    return fig, ax


def hrp_dashboard(
    result: HRPResult,
    *,
    n_clusters: int | None = None,
    figsize: tuple[float, float] = (14, 10),
) -> tuple[plt.Figure, dict]:
    """Dendrogram, quasi-diagonal correlation heatmap and weight comparison
    on one figure.  Returns the figure and a dict of axes."""
    if len(result.order) < 2:
        raise ValueError("the dashboard needs at least two assets")
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax_tree = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, :])

    hrp_dendrogram(result, ax=ax_tree, n_clusters=n_clusters)
    corr = result.ordered_corr
    im = ax_heat.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = np.arange(len(corr))
    ax_heat.set_xticks(ticks)
    ax_heat.set_yticks(ticks)
    ax_heat.set_xticklabels([str(c) for c in corr.columns], rotation=90)
    ax_heat.set_yticklabels([str(c) for c in corr.index])
    ax_heat.set_title("Correlation (quasi-diagonal order)")
    fig.colorbar(im, ax=ax_heat, shrink=0.8)
    allocation_comparison_plot(result, ax=ax_bar)
    fig.tight_layout()
    return fig, {"dendrogram": ax_tree, "heatmap": ax_heat, "weights": ax_bar}
