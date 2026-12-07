"""Synthetic field generators for the ``reduce`` tests (known optimal truncations)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from uqkit.core import FieldSpec, mesh_hash

__all__ = ["p1_mass_matrix", "decaying_spectrum_fields", "two_zone_fields"]


def p1_mass_matrix(x: np.ndarray) -> sp.csr_matrix:
    """Consistent P1 mass matrix (tridiagonal, SPD) on the sorted 1D nodes ``x``."""
    h = np.diff(np.asarray(x, float))
    n = x.size
    d = np.zeros(n)
    d[:-1] += h / 3
    d[1:] += h / 3
    return sp.diags([h / 6, d, h / 6], [-1, 0, 1], format="csr")


def decaying_spectrum_fields(n: int, spec: FieldSpec, decay: float = 0.5, seed: int = 0,
                             rank: int | None = None) -> np.ndarray:
    """``(n, *sample_shape)`` samples ``sum_k decay^k g_k phi_k`` with ``g_k ~ N(0,1)`` and
    ``phi_k`` W-orthonormal (random), a fast-decaying spectrum; plus a constant offset."""
    rng = np.random.default_rng(seed)
    M = int(np.prod(spec.sample_shape))
    r = min(rank or n, M, n)
    Phi = rng.standard_normal((r, *spec.sample_shape))
    G = Phi.reshape(r, -1) @ spec.apply_weights(Phi.reshape(r, *spec.sample_shape)).reshape(r, -1).T
    d, V = np.linalg.eigh(G)
    Phi = ((V / np.sqrt(d)) @ V.T @ Phi.reshape(r, -1)).reshape(Phi.shape)
    g = rng.standard_normal((n, r)) * decay ** np.arange(r)
    off = rng.standard_normal(spec.sample_shape)
    return off + np.tensordot(g, Phi, axes=(1, 0))


def two_zone_fields(n: int = 40, n_nodes: int = 80, seed: int = 0) -> tuple[np.ndarray, FieldSpec]:
    """1D field on nodes split into zone A (low weight 1, raw amplitude 10) and zone B (weight
    1000, raw amplitude 1).  Unweighted POD ranks the zone-A pattern first, W-weighted POD the
    zone-B one, so a rank-1 unweighted truncation is clearly suboptimal in the W norm."""
    rng = np.random.default_rng(seed)
    h = n_nodes // 2
    w = np.r_[np.full(h, 1.0), np.full(n_nodes - h, 1000.0)]
    x = np.linspace(0, 1, n_nodes)
    ga = np.r_[np.sin(np.pi * np.linspace(0, 1, h)), np.zeros(n_nodes - h)]
    gb = np.r_[np.zeros(h), np.sin(2 * np.pi * np.linspace(0, 1, n_nodes - h))]
    X = 10 * rng.standard_normal((n, 1)) * ga + 1.0 * rng.standard_normal((n, 1)) * gb
    spec = FieldSpec("v", n_nodes, w, mesh_hash(x, w), coords=x[:, None])
    return X[..., None], spec
