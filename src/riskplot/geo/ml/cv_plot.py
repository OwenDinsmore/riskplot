"""Visualising spatial cross-validation folds."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from ..choropleth import _resolve_locations, choropleth

__all__ = ["plot_spatial_folds"]

_MIXED_LABEL = "Multiple folds"


def _splitter_label_column(splitter: Any) -> str | None:
    """Return the DataFrame column a splitter reads its block labels from."""
    for attr in ("block", "region_col"):
        column = getattr(splitter, attr, None)
        if isinstance(column, str):
            return column
    return None


def _to_iso3(geo: pd.Series) -> pd.Series:
    """Resolve per-sample map keys (codes or names) to ISO alpha-3 codes."""
    frame = pd.DataFrame({"_loc": geo.astype(str).to_numpy()})
    resolved = _resolve_locations(frame, resolve=True)["_iso"]
    return pd.Series(resolved.to_numpy(), dtype=object).where(geo.notna().to_numpy())


def _fold_colormap(cmap: Any, n_classes: int):
    """Return a colormap with ``n_classes`` visually distinct colours.

    Qualitative (listed) colormaps such as ``tab10`` only hold a fixed number
    of colours; asking for more silently repeats them, which would paint two
    different folds identically.  In that case fall back to evenly spaced
    samples of a continuous colormap.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    base = plt.get_cmap(cmap)
    if isinstance(base, ListedColormap) and n_classes > base.N:
        base = plt.get_cmap("turbo")
    if isinstance(base, ListedColormap):
        colors = base(np.arange(n_classes))
    else:
        colors = base(np.linspace(0.0, 1.0, n_classes))
    return ListedColormap(colors, name=f"{base.name}_folds")


def plot_spatial_folds(
    splitter: Any,
    X: Any,
    geo: pd.Series,
    *,
    groups: Any = None,
    location: str = "iso_a3",
    cmap: str = "tab10",
    ax: Any = None,
    title: str | None = "Spatial CV folds",
):
    """Render each CV test fold as a distinctly coloured region on a map.

    Drawing the folds geographically makes leakage between adjacent regions
    obvious: a fold that straddles a boundary is easy to spot.

    Parameters
    ----------
    splitter : object
        A splitter exposing ``split(X, groups=...)`` such as
        :class:`~riskplot.geo.ml.splitters.SpatialBlockCV`.
    X : array-like or pandas.DataFrame
        Samples passed to ``splitter.split``.
    geo : pandas.Series
        Per-sample geographic key (ISO alpha-3 codes or country names) used
        to place each sample on the map.  Names are resolved to ISO codes.
    groups : array-like, optional
        Block/region labels passed to ``splitter.split``.  When omitted, the
        splitter's own label column (``block`` for
        :class:`~riskplot.geo.ml.splitters.SpatialBlockCV`, ``region_col`` for
        :class:`~riskplot.geo.ml.splitters.LeaveRegionOut`) is used if ``X``
        is a DataFrame carrying it; otherwise ``geo`` is used as the groups.
    location : str, default "iso_a3"
        Kept for API compatibility; keys in ``geo`` may be ISO alpha-3 codes
        or country names regardless of this value.
    cmap : str, default "tab10"
        Colormap used to distinguish folds.  Qualitative colormaps with fewer
        colours than folds fall back to ``turbo`` so no two folds share a
        colour.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes

    Warns
    -----
    UserWarning
        If a map region's samples fall into more than one test fold.  Such
        regions are drawn in an extra "Multiple folds" class rather than being
        silently coloured by whichever fold happened to come last.
    """
    geo = pd.Series(np.asarray(geo, dtype=object).ravel())
    n_samples = len(X)
    if len(geo) != n_samples:
        raise ValueError(
            f"geo has {len(geo)} entries but X has {n_samples} samples; "
            "they must align one-to-one"
        )
    if groups is not None:
        groups = np.asarray(groups).ravel()
        if len(groups) != n_samples:
            raise ValueError(
                f"groups has {len(groups)} entries but X has {n_samples} samples"
            )
        splits = splitter.split(X, groups=groups)
    else:
        column = _splitter_label_column(splitter)
        if isinstance(X, pd.DataFrame) and column is not None and column in X:
            # Let the splitter use its configured block column instead of
            # overriding it with the (usually finer) map keys.
            splits = splitter.split(X)
        else:
            splits = splitter.split(X, groups=geo.to_numpy())

    iso = _to_iso3(geo)
    folds_by_region: dict[str, set[int]] = {}
    n_folds = 0
    for fold, (_, test_index) in enumerate(splits):
        n_folds = fold + 1
        for key in iso.iloc[np.asarray(test_index)].dropna().unique():
            folds_by_region.setdefault(key, set()).add(fold)

    if not folds_by_region:
        raise ValueError(
            "The splitter produced no folds, or no sample in `geo` could be "
            "resolved to a country"
        )

    mixed = sorted(k for k, f in folds_by_region.items() if len(f) > 1)
    if mixed:
        preview = ", ".join(mixed[:5]) + (", ..." if len(mixed) > 5 else "")
        warnings.warn(
            f"{len(mixed)} region(s) have samples in more than one test fold "
            f"({preview}); they are shown as {_MIXED_LABEL!r}. Pass `groups` "
            "aligned with the map regions to hold whole regions out together.",
            UserWarning,
            stacklevel=2,
        )

    n_classes = n_folds + (1 if mixed else 0)
    series = pd.Series(
        {
            key: float(min(f)) if len(f) == 1 else float(n_folds)
            for key, f in folds_by_region.items()
        },
        dtype=float,
    )
    # Unit-width bins centred on the integer fold ids: one colour per fold.
    breaks = np.arange(-0.5, n_classes + 0.5, 1.0)
    ax = choropleth(
        series,
        location=location,
        cmap=_fold_colormap(cmap, n_classes),
        breaks=breaks,
        ax=ax,
        title=title,
    )

    legend = ax.get_legend()
    if legend is not None:
        labels = [f"Fold {i + 1}" for i in range(n_folds)]
        if mixed:
            labels.append(_MIXED_LABEL)
        for text, label in zip(legend.get_texts(), labels):
            text.set_text(label)
        legend.set_title("Test fold")
    return ax
