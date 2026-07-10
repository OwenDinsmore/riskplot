"""World geometry loading for choropleths and maps.

Two paths are supported:

``source="bundled"`` (default)
    Loads the simplified admin-0 GeoJSON shipped with riskplot.  This works
    with no optional dependencies and is sufficient for country-level
    choropleths.  Geometry is returned as a lightweight in-memory structure.

``source="naturalearth"``
    Loads full-resolution Natural Earth geometry via ``geopandas`` and
    therefore requires the ``[geo]`` extra.  Use this for custom CRS work,
    spatial operations, or higher-resolution rendering.

No network access is performed: the bundled geometry is packaged data and the
Natural Earth path relies on ``geopandas``'s own local dataset handling.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

from .._optional import require

_BUNDLED_FILE = "world_admin0_simplified.geojson"


@dataclass(frozen=True)
class WorldGeometry:
    """A simple, dependency-free container for admin-0 country geometry.

    Attributes
    ----------
    features : list of dict
        GeoJSON ``Feature`` objects, each with an ``iso_a3`` property.
    """

    features: list[dict[str, Any]]

    def iso_codes(self) -> list[str]:
        """Return the alpha-3 codes present in the geometry."""
        return [f["properties"]["iso_a3"] for f in self.features]

    def by_iso(self) -> dict[str, dict[str, Any]]:
        """Return a mapping of alpha-3 code to GeoJSON feature."""
        return {f["properties"]["iso_a3"]: f for f in self.features}

    def __len__(self) -> int:
        return len(self.features)


@lru_cache(maxsize=1)
def _load_bundled() -> WorldGeometry:
    source = resources.files("riskplot.data").joinpath(_BUNDLED_FILE)
    with resources.as_file(source) as path:
        with open(path, encoding="utf-8") as handle:
            geojson = json.load(handle)
    return WorldGeometry(features=geojson["features"])


def load_world(
    source: str = "bundled",
    *,
    resolution: str = "110m",
):
    """Load world admin-0 geometry.

    Parameters
    ----------
    source : {"bundled", "naturalearth"}, default "bundled"
        ``"bundled"`` returns the packaged simplified geometry as a
        :class:`WorldGeometry`.  ``"naturalearth"`` returns a
        ``geopandas.GeoDataFrame`` and requires the ``[geo]`` extra.
    resolution : str, default "110m"
        Natural Earth resolution (``"110m"``, ``"50m"`` or ``"10m"``).  Ignored
        for the bundled source.

    Returns
    -------
    WorldGeometry or geopandas.GeoDataFrame
        The loaded geometry.

    Raises
    ------
    ImportError
        If ``source="naturalearth"`` and the ``[geo]`` extra is not installed.
    ValueError
        If ``source`` is not recognised.
    """
    if source == "bundled":
        return _load_bundled()
    if source == "naturalearth":
        return _load_naturalearth(resolution)
    raise ValueError(
        f"Unknown geometry source {source!r}; expected 'bundled' or 'naturalearth'"
    )


def _load_naturalearth(resolution: str):
    """Load Natural Earth geometry via geopandas.

    Requires the ``[geo]`` extra.  The returned GeoDataFrame is normalised to
    carry an ``iso_a3`` column so it can be used interchangeably with the
    bundled geometry by downstream plotters.
    """
    gpd = require("geopandas")
    # TODO: geopandas >= 1.0 removed the packaged naturalearth datasets. Resolve
    # the geometry via the `naturalearth` helper package when available and fall
    # back to a clear error otherwise. For now, surface an actionable message.
    raise NotImplementedError(
        "TODO: Natural Earth loading at resolution "
        f"{resolution!r} is not yet wired up. Use source='bundled', or pass a "
        "custom GeoDataFrame directly to the plotter. geopandas is available: "
        f"{gpd.__version__}."
    )
