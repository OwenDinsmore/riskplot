"""Spatial-weights construction from the bundled country adjacency table.

Used by the autocorrelation diagnostics.  Weights are built in numpy from a
land-adjacency table derived from the bundled geometry, so the core install can
compute Moran's I and Getis-Ord without ``libpysal``/``esda``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def adjacency() -> dict[str, list[str]]:
    """Return the bundled ``{iso_a3: [neighbour iso_a3, ...]}`` table."""
    source = resources.files("riskplot.data").joinpath("country_adjacency.json")
    with resources.as_file(source) as path:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)["adjacency"]


def resolve_regions(keys: pd.Index | np.ndarray) -> list[str | None]:
    """Resolve region keys to ISO alpha-3 codes (pass-through if already ISO)."""
    from ..countries import CountryResolver, _iso_index

    valid = _iso_index()["a3"]
    resolver = CountryResolver()
    out: list[str | None] = []
    for key in keys:
        code = str(key).strip().upper()
        out.append(code if code in valid else resolver.resolve(str(key)).iso_a3)
    return out


def build_weights(
    values_by_region: pd.Series, *, star: bool = False
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build a row-standardised spatial-weights matrix for present regions.

    Regions with no neighbour also present in ``values_by_region`` are dropped
    (they carry no spatial information).

    Parameters
    ----------
    values_by_region : pandas.Series
        Region-level values, indexed by geographic key.
    star : bool, default False
        If ``True``, include each region as its own neighbour (for Getis-Ord
        Gi*).

    Returns
    -------
    values : numpy.ndarray
        Values for the kept regions, ordered to match ``weights``.
    weights : numpy.ndarray
        Row-standardised ``(n, n)`` weights matrix.
    kept : list of str
        ISO alpha-3 codes of the kept regions, in row order.
    """
    adj = adjacency()
    iso = resolve_regions(values_by_region.index)
    present: dict[str, float] = {}
    for code, value in zip(iso, values_by_region.to_numpy(dtype=float)):
        if code is not None and code in adj:
            present[code] = value

    codes = list(present)
    index = {code: i for i, code in enumerate(codes)}
    n = len(codes)
    binary = np.zeros((n, n), dtype=float)
    for code in codes:
        for neighbour in adj[code]:
            if neighbour in index:
                binary[index[code], index[neighbour]] = 1.0
    if star:
        np.fill_diagonal(binary, 1.0)

    keep_mask = binary.sum(axis=1) > 0
    if not keep_mask.all():
        binary = binary[keep_mask][:, keep_mask]
        codes = [c for c, keep in zip(codes, keep_mask) if keep]

    values = np.array([present[c] for c in codes], dtype=float)
    row_sums = binary.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = np.where(row_sums > 0, binary / row_sums, 0.0)
    return values, weights, codes
