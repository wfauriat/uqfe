"""Saltelli / Jansen sampling matrices for variance-based (Sobol') sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc

from uqkit.core.params import ParamSpace

__all__ = ["SaltelliMatrices", "SaltelliLayout"]


@dataclass(frozen=True)
class SaltelliLayout:
    """Row layout of the stacked Saltelli array (blocks of ``N`` rows each), in this order::

        A, B, AB_1, ..., AB_d, [BA_1, ..., BA_d]        (BA only if ``second_order``)

    ``AB_i`` equals ``A`` except column ``i``, taken from ``B`` (Saltelli 2010; the Jansen and
    Saltelli estimators use ``f(A), f(B), f(AB_i)``); ``BA_i`` equals ``B`` except column
    ``i``, taken from ``A`` (needed for second-order indices, Saltelli 2002).
    """

    N: int
    d: int
    second_order: bool = False

    @property
    def n_blocks(self) -> int:
        return 2 + self.d + (self.d if self.second_order else 0)

    @property
    def n_total(self) -> int:
        return self.N * self.n_blocks

    def block(self, k: int) -> slice:
        """Row slice of block ``k`` (0=A, 1=B, 2+i=AB_i, 2+d+i=BA_i)."""
        return slice(k * self.N, (k + 1) * self.N)

    def index(self, name: str, i: int | None = None) -> slice:
        """Row slice of ``"A"``, ``"B"``, ``"AB"`` (column ``i``) or ``"BA"`` (column ``i``)."""
        if name == "A":
            return self.block(0)
        if name == "B":
            return self.block(1)
        if i is None or not 0 <= i < self.d:
            raise ValueError("column index i required in [0, d)")
        if name == "AB":
            return self.block(2 + i)
        if name == "BA" and self.second_order:
            return self.block(2 + self.d + i)
        raise ValueError(f"unknown block {name!r}")

    def split(self, Y: np.ndarray) -> dict[str, np.ndarray]:
        """Slice outputs (first axis ``n_total``) into ``{"A", "B", "AB": (d,N,...),
        "BA": (d,N,...)}``."""
        Y = np.asarray(Y)
        if len(Y) != self.n_total:
            raise ValueError(f"expected {self.n_total} rows, got {len(Y)}")
        out = {"A": Y[self.index("A")], "B": Y[self.index("B")],
               "AB": np.stack([Y[self.index("AB", i)] for i in range(self.d)])}
        if self.second_order:
            out["BA"] = np.stack([Y[self.index("BA", i)] for i in range(self.d)])
        return out

    def assemble(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Stack ``A, B, AB_i[, BA_i]`` (each ``(N, d)``) in the documented order."""
        blocks = [A, B]
        for i in range(self.d):
            M = A.copy()
            M[:, i] = B[:, i]
            blocks.append(M)
        if self.second_order:
            for i in range(self.d):
                M = B.copy()
                M[:, i] = A[:, i]
                blocks.append(M)
        return np.concatenate(blocks)


class SaltelliMatrices:
    """Design producing the stacked Saltelli array from a ``2d``-dimensional base sample.

    The base sample ``(N, 2d)`` (``base`` = ``"sobol"`` scrambled, ``"halton"`` or ``"mc"``)
    is split into ``A = base[:, :d]`` and ``B = base[:, d:]`` (Saltelli 2010: independent
    halves of one low-discrepancy sequence).  ``generate`` needs ``n = N * n_blocks`` (see
    ``SaltelliLayout``); ``N`` a power of two is best for Sobol.  Growing a plan
    (``existing`` non-empty) is not supported and raises.
    """

    def __init__(self, second_order: bool = False, base: str = "sobol") -> None:
        if base not in ("sobol", "halton", "mc"):
            raise ValueError("base must be 'sobol', 'halton' or 'mc'")
        self.second_order, self.base = second_order, base

    def config(self) -> dict[str, Any]:
        return {"second_order": self.second_order, "base": self.base}

    def layout(self, d: int, N: int) -> SaltelliLayout:
        """Layout for base size ``N`` in dimension ``d``."""
        return SaltelliLayout(N, d, self.second_order)

    def n_points(self, d: int, N: int) -> int:
        """Total number of model runs for base size ``N``."""
        return self.layout(d, N).n_total

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        if existing is not None and len(existing):
            raise ValueError("SaltelliMatrices cannot be augmented; generate it in one go")
        d = space.d
        blocks = SaltelliLayout(1, d, self.second_order).n_blocks
        if n % blocks or n == 0:
            raise ValueError(f"n must be a positive multiple of {blocks} (= N*(d+2)...); got {n}")
        N = n // blocks
        if self.base == "mc":
            base = rng.random((N, 2 * d))
        else:
            import warnings
            eng = (qmc.Sobol if self.base == "sobol" else qmc.Halton)(
                2 * d, scramble=True, seed=int(rng.integers(2**31)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                base = eng.random(N)
        return self.layout(d, N).assemble(base[:, :d], base[:, d:])
