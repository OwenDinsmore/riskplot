"""Value-scaled cartograms (Phase 3).

Cartograms distort country geometry so that area encodes a value.  Scaffolded
with a typed signature and docstring; implementation lands in Phase 3.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def cartogram(
    data: pd.DataFrame | pd.Series,
    *,
    location: str = "iso_a3",
    value: str | None = None,
    resolve: bool = True,
    method: str = "dorling",
    ax: Any = None,
    **kwargs,
):
    """Render a value-scaled cartogram.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        Values to map.
    location : str, default "iso_a3"
        Column of ISO alpha-3 codes, or raw names when ``resolve``.
    value : str, optional
        Column of values used to scale geometry.
    resolve : bool, default True
        Auto-resolve raw country names to ISO alpha-3 codes.
    method : {"dorling", "contiguous"}, default "dorling"
        Cartogram algorithm.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    **kwargs
        Additional styling options.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    NotImplementedError
        This plotter is scheduled for Phase 3.
    """
    raise NotImplementedError(
        "TODO(Phase 3): implement Dorling (circle-packing) and contiguous "
        "cartograms scaling geometry by `value`."
    )
