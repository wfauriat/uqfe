"""Extra test functions for GP calibration checks (U3.1)."""

from __future__ import annotations

import numpy as np

__all__ = ["rough2d"]


def rough2d(U) -> np.ndarray:
    """Moderately rough 2-D function on the unit cube (short-scale oscillation + trend)."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    x, y = U[:, 0], U[:, 1]
    return np.sin(11.0 * x) * np.cos(7.0 * y) + 0.5 * np.sin(23.0 * x * y) + x - 0.5 * y
