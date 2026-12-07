"""Scrambled quasi-Monte Carlo sequences (Sobol, Halton) via ``scipy.stats.qmc``."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.stats import qmc

from uqkit.core.params import ParamSpace

__all__ = ["Sobol", "Halton"]


class _QMCDesign:
    """Shared logic.  Scrambling seed: ``seed`` if given, else drawn from ``rng``.

    Continuation: with a fixed ``seed`` and ``existing`` equal to the first ``len(existing)``
    points of this very sequence (checked numerically), the new points are the next ones of the
    sequence (the engine is fast-forwarded), so chunked growth in ``Study`` yields one
    low-discrepancy sequence.  Otherwise (no ``seed``, or ``existing`` came from elsewhere) the
    new points are a fresh independently scrambled sequence from ``rng``.
    """

    def __init__(self, seed: int | None = None, scramble: bool = True) -> None:
        self.seed, self.scramble = seed, scramble

    def config(self) -> dict[str, Any]:
        return {"seed": self.seed, "scramble": self.scramble}

    def _engine(self, d: int, seed: int) -> Any:
        raise NotImplementedError

    @staticmethod
    def _draw(engine: Any, n: int) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "balance properties" warning for n != 2^m
            return np.asarray(engine.random(n))

    def sequence(self, d: int, n: int, seed: int | None = None) -> np.ndarray:
        """First ``n`` points of the sequence scrambled with ``seed`` (default ``self.seed``)."""
        s = self.seed if seed is None else seed
        return self._draw(self._engine(d, 0 if s is None else s), n)

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        d = space.d
        m = 0 if existing is None else len(existing)
        if self.seed is not None and m > 0:
            head = self.sequence(d, m + n)
            if np.allclose(head[:m], existing, atol=1e-12):
                return head[m:]
        seed = self.seed if (self.seed is not None and m == 0) else int(rng.integers(2**31))
        return self._draw(self._engine(d, seed), n)


class Sobol(_QMCDesign):
    """Scrambled Sobol' sequence (Joe-Kuo direction numbers, Owen-type scrambling).

    Best with ``n`` a power of two (balance property); other ``n`` work, without warning.
    """

    def _engine(self, d: int, seed: int) -> Any:
        return qmc.Sobol(d, scramble=self.scramble, seed=seed)


class Halton(_QMCDesign):
    """Scrambled (random-digit-permutation) Halton sequence."""

    def _engine(self, d: int, seed: int) -> Any:
        return qmc.Halton(d, scramble=self.scramble, seed=seed)
