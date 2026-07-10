"""Spatial cross-validation splitters (Phase 3).

scikit-learn-compatible splitters that respect spatial structure, so that
adjacent regions do not leak between train and test folds.  Scaffolded with
typed signatures and docstrings; implementations land in Phase 3.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np


class SpatialBlockCV:
    """Block-based spatial cross-validator.

    Partitions samples into contiguous spatial blocks and assigns whole blocks
    to folds, optionally buffering block boundaries to reduce leakage between
    neighbouring regions.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds.
    block : str, default "region"
        Column/key defining spatial blocks.
    buffer : float, default 0.0
        Buffer distance (in the geometry's units) applied around test blocks to
        exclude near-boundary training samples.
    random_state : int, optional
        Seed for reproducible block-to-fold assignment.
    """

    def __init__(
        self,
        n_splits: int = 5,
        block: str = "region",
        buffer: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.block = block
        self.buffer = buffer
        self.random_state = random_state

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate ``(train_index, test_index)`` pairs.

        Raises
        ------
        NotImplementedError
            Scheduled for Phase 3.
        """
        raise NotImplementedError(
            "TODO(Phase 3): assign spatial blocks to folds and yield index "
            "arrays, honouring `buffer` around test blocks."
        )

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splitting iterations."""
        return self.n_splits


class LeaveRegionOut:
    """Leave-one-region-out cross-validator.

    Yields one fold per unique region, holding out all samples in that region.

    Parameters
    ----------
    region_col : str
        Column identifying the region of each sample.
    """

    def __init__(self, region_col: str) -> None:
        self.region_col = region_col

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate ``(train_index, test_index)`` pairs, one per region.

        Raises
        ------
        NotImplementedError
            Scheduled for Phase 3.
        """
        raise NotImplementedError(
            "TODO(Phase 3): yield one held-out fold per unique region value."
        )

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splitting iterations (unique regions).

        Raises
        ------
        NotImplementedError
            Scheduled for Phase 3.
        """
        raise NotImplementedError(
            "TODO(Phase 3): return the count of unique region values."
        )
