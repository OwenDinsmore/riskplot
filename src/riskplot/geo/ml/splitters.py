"""Spatial cross-validation splitters.

scikit-learn-compatible splitters that respect spatial structure, so that
whole regions -- not random rows -- are held out together.  This prevents the
optimistic bias you get when spatially autocorrelated neighbours land in both
the train and test folds.  Implemented in numpy; scikit-learn is not required.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["SpatialBlockCV", "LeaveRegionOut"]


def _resolve_groups(X: Any, groups: Any, column: str | None) -> np.ndarray:
    """Return a per-sample block/region label array.

    Preference order: an explicit ``groups`` argument, then a named column of a
    DataFrame ``X``.
    """
    if groups is not None:
        return np.asarray(groups)
    if isinstance(X, pd.DataFrame) and column is not None and column in X.columns:
        return X[column].to_numpy()
    raise ValueError(
        "Spatial splitters need block/region labels: pass `groups`, or a "
        f"DataFrame X containing the {column!r} column"
    )


def _coords(X: Any) -> np.ndarray | None:
    """Return an ``(n, 2)`` lon/lat array if ``X`` carries coordinate columns."""
    if isinstance(X, pd.DataFrame) and {"lat", "lon"}.issubset(X.columns):
        return np.column_stack(
            [X["lon"].to_numpy(dtype=float), X["lat"].to_numpy(dtype=float)]
        )
    return None


#: Mean Earth radius in kilometres (IUGG), used for ``buffer_unit="km"``.
EARTH_RADIUS_KM = 6371.0088

_BUFFER_UNITS = ("deg", "km")


def _min_central_angle(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Great-circle distance (radians) from each of ``points`` to its nearest
    target.

    Both arrays are ``(n, 2)`` lon/lat in degrees.  Uses unit vectors and
    ``atan2(|a x b|, a . b)``, which is accurate at all separations, handles the
    antimeridian, and is processed in chunks to bound memory.
    """

    def unit(lonlat: np.ndarray) -> np.ndarray:
        lon = np.radians(lonlat[:, 0])
        lat = np.radians(lonlat[:, 1])
        cos_lat = np.cos(lat)
        return np.column_stack(
            [cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)]
        )

    a = unit(points)
    b = unit(targets)
    out = np.empty(len(a))
    chunk = max(1, 2_000_000 // max(len(b), 1))
    for start in range(0, len(a), chunk):
        block = a[start : start + chunk]
        dot = block @ b.T
        cross = np.linalg.norm(np.cross(block[:, None, :], b[None, :, :]), axis=-1)
        out[start : start + chunk] = np.arctan2(cross, dot).min(axis=1)
    return out


class SpatialBlockCV:
    """Block-based spatial cross-validator.

    Samples are grouped into spatial blocks (for example administrative
    regions); whole blocks are assigned to folds so a block never appears in
    both train and test.  Optionally, training samples within ``buffer`` of any
    test sample are dropped to further reduce boundary leakage.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds. Capped at the number of distinct blocks.
    block : str, default "region"
        Column of a DataFrame ``X`` that defines the blocks, used when
        ``groups`` is not passed to :meth:`split`.
    buffer : float, default 0.0
        Exclusion radius applied around test samples, measured as great-circle
        distance in ``buffer_unit``. Only applied when ``X`` carries
        ``lat``/``lon`` columns (decimal degrees).
    buffer_unit : {"deg", "km"}, default "deg"
        Unit of ``buffer``: degrees of arc along the sphere (one degree is
        about 111.2 km anywhere on Earth), or kilometres.
    random_state : int, optional
        Seed for shuffling blocks across folds.

    Notes
    -----
    This behaves like ``GroupKFold`` over spatial blocks, with an optional
    coordinate buffer.  Buffer distances are great-circle distances, so points
    on either side of the antimeridian (longitude +/-180) are recognised as
    neighbours and a degree of longitude near the poles is not mistaken for a
    degree at the equator.  Training samples with missing coordinates are
    kept.
    """

    def __init__(
        self,
        n_splits: int = 5,
        block: str = "region",
        buffer: float = 0.0,
        buffer_unit: str = "deg",
        random_state: int | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if buffer < 0:
            raise ValueError("buffer must be non-negative")
        if buffer_unit not in _BUFFER_UNITS:
            raise ValueError(
                f"buffer_unit must be one of {_BUFFER_UNITS}, got {buffer_unit!r}"
            )
        self.n_splits = n_splits
        self.block = block
        self.buffer = buffer
        self.buffer_unit = buffer_unit
        self.random_state = random_state

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate ``(train_index, test_index)`` pairs.

        Parameters
        ----------
        X : array-like or pandas.DataFrame
            Samples. A DataFrame may supply the block column and optional
            ``lat``/``lon`` columns for buffering.
        y : ignored
        groups : array-like, optional
            Per-sample block labels; overrides the ``block`` column.

        Yields
        ------
        train_index, test_index : numpy.ndarray
        """
        labels = _resolve_groups(X, groups, self.block)
        n_samples = len(labels)
        indices = np.arange(n_samples)
        unique = np.unique(labels)

        n_splits = min(self.n_splits, unique.size)
        rng = np.random.default_rng(self.random_state)
        shuffled = unique.copy()
        rng.shuffle(shuffled)
        fold_of_block = {block: i % n_splits for i, block in enumerate(shuffled)}
        block_fold = np.array([fold_of_block[label] for label in labels])

        coords = _coords(X)
        for fold in range(n_splits):
            test_mask = block_fold == fold
            train_mask = ~test_mask
            if self.buffer > 0 and coords is not None:
                train_mask = self._apply_buffer(coords, test_mask, train_mask)
            yield indices[train_mask], indices[test_mask]

    def _buffer_radians(self) -> float:
        if self.buffer_unit == "km":
            return self.buffer / EARTH_RADIUS_KM
        return float(np.radians(self.buffer))

    def _apply_buffer(
        self, coords: np.ndarray, test_mask: np.ndarray, train_mask: np.ndarray
    ) -> np.ndarray:
        """Drop training points within ``buffer`` (great-circle) of any test point."""
        finite = np.isfinite(coords).all(axis=1)
        test_pts = coords[test_mask & finite]
        candidates = np.where(train_mask & finite)[0]
        keep = train_mask.copy()
        if test_pts.size == 0 or candidates.size == 0:
            return keep
        nearest = _min_central_angle(coords[candidates], test_pts)
        keep[candidates[nearest < self._buffer_radians()]] = False
        return keep

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of folds (capped at the number of blocks)."""
        if X is None and groups is None:
            return self.n_splits
        try:
            labels = _resolve_groups(X, groups, self.block)
        except ValueError:
            return self.n_splits
        return min(self.n_splits, np.unique(labels).size)


class LeaveRegionOut:
    """Leave-one-region-out cross-validator.

    Yields one fold per unique region, holding out all samples in that region.

    Parameters
    ----------
    region_col : str
        Column of a DataFrame ``X`` identifying each sample's region, used when
        ``groups`` is not passed to :meth:`split`.
    """

    def __init__(self, region_col: str) -> None:
        self.region_col = region_col

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate ``(train_index, test_index)`` pairs, one per region."""
        labels = _resolve_groups(X, groups, self.region_col)
        indices = np.arange(len(labels))
        for region in np.unique(labels):
            test_mask = labels == region
            yield indices[~test_mask], indices[test_mask]

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of unique regions."""
        labels = _resolve_groups(X, groups, self.region_col)
        return int(np.unique(labels).size)
