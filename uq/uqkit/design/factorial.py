"""Full factorial grids."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np

from uqkit.core.params import ParamSpace

__all__ = ["FullFactorial"]


class FullFactorial:
    """Tensor grid with ``levels[i]`` values in dimension ``i`` (an int applies to all).

    ``endpoints=False`` (default): cell centers ``(k + 1/2)/L``; ``endpoints=True``: grid
    ``k/(L-1)`` including 0 and 1 (``L = 1`` gives 0.5).  Row order is C-order (last dimension
    fastest).  ``generate`` needs ``n == n_points(d)`` for a fresh plan; with ``existing`` (a
    prefix of the grid) it returns the next ``n`` rows, so a grid can be run in chunks.
    """

    def __init__(self, levels: int | Sequence[int], endpoints: bool = False) -> None:
        self.levels = levels if isinstance(levels, int) else tuple(int(v) for v in levels)
        self.endpoints = endpoints
        if np.any(np.asarray(self.levels) < 1):
            raise ValueError("levels must be >= 1")

    def config(self) -> dict[str, Any]:
        lv = self.levels if isinstance(self.levels, int) else list(self.levels)
        return {"levels": lv, "endpoints": self.endpoints}

    def _levels(self, d: int) -> tuple[int, ...]:
        if isinstance(self.levels, int):
            return (self.levels,) * d
        if len(self.levels) != d:
            raise ValueError(f"{len(self.levels)} level counts for d={d}")
        return self.levels

    def n_points(self, d: int) -> int:
        """Total number of grid points."""
        return int(np.prod(self._levels(d)))

    def grid(self, d: int) -> np.ndarray:
        """The full grid ``(prod(levels), d)``."""
        axes = []
        for L in self._levels(d):
            if self.endpoints:
                axes.append(np.array([0.5]) if L == 1 else np.linspace(0.0, 1.0, L))
            else:
                axes.append((np.arange(L) + 0.5) / L)
        return np.array(list(itertools.product(*axes)), dtype=float).reshape(-1, d)

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        G = self.grid(space.d)
        m = 0 if existing is None else len(existing)
        if m + n > len(G) or (m == 0 and n != len(G)):
            raise ValueError(f"full factorial has {len(G)} points; requested {n} after {m}")
        if m and not np.allclose(G[:m], existing):
            raise ValueError("existing is not a prefix of this factorial grid")
        return G[m:m + n]
