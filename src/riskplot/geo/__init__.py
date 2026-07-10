"""Geospatial mapping for riskplot.

Public surface:

* :class:`CountryResolver`, :class:`CountryMatch`, :func:`to_iso3`,
  :func:`normalize_countries` -- alias-aware country-code reconciliation.
* :func:`choropleth` -- country choropleth maps (matplotlib / plotly).
* :func:`globe` -- interactive 3D globe (requires the ``[plotly]`` extra).
* :func:`bubble_map`, :func:`hexbin_map`, :func:`cartogram` -- additional map
  types (Phase 2 / Phase 3).
* :func:`load_world` -- bundled or Natural Earth geometry loading.

Heavy dependencies (``geopandas``, ``plotly``) are imported lazily inside the
functions that need them, so importing :mod:`riskplot.geo` is always cheap.
"""

from __future__ import annotations

from . import ml as ml
from .cartogram import cartogram
from .choropleth import choropleth
from .countries import (
    CountryMatch,
    CountryResolver,
    normalize_countries,
    to_iso3,
)
from .geometry import WorldGeometry, load_world
from .globe import globe
from .points import bubble_map, hexbin_map

__all__ = [
    "CountryResolver",
    "CountryMatch",
    "to_iso3",
    "normalize_countries",
    "choropleth",
    "globe",
    "bubble_map",
    "hexbin_map",
    "cartogram",
    "load_world",
    "WorldGeometry",
]
