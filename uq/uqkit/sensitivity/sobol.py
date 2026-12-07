r"""Variance-based (Sobol') sensitivity indices on the unit cube.

For independent inputs and ``Y = f(U)`` with ``V = Var Y``::

    V_i  = Var(E[Y | U_i])         S_i  = V_i / V        (first order)
    VT_i = E[Var(Y | U_~i)]        ST_i = VT_i / V       (total)
    V_ij = Var(E[Y | U_i, U_j]) - V_i - V_j              (second order, closed form)

Estimators use the Saltelli layout of ``uqkit.design.SaltelliMatrices`` (blocks ``A, B,
AB_i[, BA_i]`` of ``N`` rows, ``AB_i`` = ``A`` with column ``i`` from ``B``) with outputs
centred by their overall mean ``m0``::

    saltelli:  V_i  = mean( B (AB_i - A) )                    (Saltelli et al. 2010)
    jansen:    V_i  = V - mean( (B - AB_i)^2 ) / 2            (Jansen 1999)
    both:      VT_i = mean( (A - AB_i)^2 ) / 2                (Jansen 1999)
               V    = mean over A and B of (Y - m0)^2
               V_ij = mean(AB_i BA_j) - mean(A B) - V_i - V_j (Saltelli 2002; i<j, symmetrised)

Indices are *unclipped* estimates (they may leave ``[0, 1]`` by estimator noise).  Confidence
intervals are percentile bootstrap intervals over the ``N`` rows (the same resampled rows are
used in every block; ``n_boot`` resamples, level ``level``).

Non-uniform inputs: the design lives in the unit cube and the model is evaluated at
``ParamSpace.from_unit(U)``; for independent inputs the indices are invariant under the
monotone per-input transform ``U_i -> theta_i``, so they are the indices of ``theta``.

Vector / field outputs: indices are computed independently for every output component
(trailing axes of ``Y`` are kept), see ``uqkit.sensitivity.field`` for field-specific tools.

Failures: a row index ``n`` is used only if all blocks produced finite outputs at ``n``; NaN
rows are counted in ``n_failed`` and the number of discarded row-tuples in ``N_dropped``.
Constant outputs (``V`` zero up to rounding) give indices 0 (no NaN, no warnings).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from uqkit.core.distributions import Normal, Uniform
from uqkit.core.params import Param, ParamSpace
from uqkit.design.saltelli import SaltelliLayout, SaltelliMatrices
from uqkit.sensitivity._adapters import as_function
from uqkit.sensitivity._results import to_jsonable
from uqkit.surrogate.pce import PolynomialChaos

__all__ = ["SobolConvergence", "SobolResult", "pce_sobol", "sobol", "sobol_convergence",
           "sobol_from_blocks", "sobol_from_dataset", "sobol_from_samples"]

_REL_FLOOR = 1e-24


@dataclass(frozen=True, eq=False)
class SobolResult:
    """Sobol indices; arrays have shape ``(d, *output_shape)`` (``(d,)`` for scalar output).

    ``*_ci`` have a leading axis of 2 (lower, upper); ``None`` if ``n_boot == 0`` (or for the
    analytic PCE route).  ``S2`` is ``(d, d, ...)`` symmetric with zero diagonal.
    """

    names: tuple[str, ...]
    S1: np.ndarray
    ST: np.ndarray
    S1_ci: np.ndarray | None = None
    ST_ci: np.ndarray | None = None
    S1_std: np.ndarray | None = None
    ST_std: np.ndarray | None = None
    S2: np.ndarray | None = None
    S2_ci: np.ndarray | None = None
    variance: np.ndarray | None = None
    mean: np.ndarray | None = None
    N: int = 0
    N_dropped: int = 0
    n_eval: int = 0
    n_failed: int = 0
    estimator: str = "saltelli"
    level: float = 0.95
    n_boot: int = 0

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary (arrays become nested lists)."""
        return to_jsonable(self)

    def ranking(self, kind: str = "ST") -> list[str]:
        """Names sorted by decreasing index (``"S1"`` or ``"ST"``; mean over output axes)."""
        v = np.asarray(getattr(self, kind))
        v = v.reshape(v.shape[0], -1).mean(1)
        return [self.names[i] for i in np.argsort(-v, kind="stable")]


@dataclass(frozen=True, eq=False)
class SobolConvergence:
    """Indices versus the base size ``N`` (nested prefixes of one design).

    ``S1, ST`` are ``(len(N), d, ...)``, ``S1_ci, ST_ci`` are ``(len(N), 2, d, ...)``.
    """

    names: tuple[str, ...]
    N: np.ndarray
    n_eval: np.ndarray
    S1: np.ndarray
    ST: np.ndarray
    S1_ci: np.ndarray | None
    ST_ci: np.ndarray | None
    results: tuple[SobolResult, ...]

    def to_dict(self) -> dict[str, Any]:
        d = to_jsonable({k: v for k, v in self.__dict__.items() if k != "results"})
        d["results"] = [r.to_dict() for r in self.results]
        return d


# ---------------------------------------------------------------------------------- engine
def _mean_prod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.mean(a * b, 0)


def partial_variances(fA, fB, fAB, fBA=None, estimator: str = "saltelli",
                      prod: Callable = _mean_prod) -> dict[str, np.ndarray]:
    """Raw partial variances from blocks ``fA, fB (N, ...)``, ``fAB (d, N, ...)`` (``fBA``).

    ``prod(a, b)`` is the sample mean of the (possibly W-weighted) product of two arrays with
    leading sample axis; returns ``m0`` (mean), ``V``, ``Vi (d, ...)``, ``VT`` and, if ``fBA``
    is given, ``Vij (d, d, ...)``.
    """
    if estimator not in ("saltelli", "jansen"):
        raise ValueError("estimator must be 'saltelli' or 'jansen'")
    m0 = 0.5 * (fA.mean(0) + fB.mean(0))
    cA, cB, cAB = fA - m0, fB - m0, fAB - m0
    V = 0.5 * (prod(cA, cA) + prod(cB, cB))
    d = fAB.shape[0]
    Vi = np.empty((d, *V.shape))
    VT = np.empty((d, *V.shape))
    for i in range(d):
        VT[i] = 0.5 * prod(cA - cAB[i], cA - cAB[i])
        if estimator == "saltelli":
            Vi[i] = prod(cB, cAB[i] - cA)
        else:
            Vi[i] = V - 0.5 * prod(cB - cAB[i], cB - cAB[i])
    out = {"m0": m0, "V": V, "Vi": Vi, "VT": VT}
    if fBA is not None:
        cBA = fBA - m0
        c0 = prod(cA, cB)
        Vij = np.zeros((d, d, *V.shape))
        for i in range(d):
            for j in range(i + 1, d):
                clo = 0.5 * (prod(cAB[i], cBA[j]) + prod(cAB[j], cBA[i]))
                Vij[i, j] = Vij[j, i] = clo - c0 - Vi[i] - Vi[j]
        out["Vij"] = Vij
    return out


def normalise(p: dict[str, np.ndarray], floor: np.ndarray | float) -> dict[str, np.ndarray]:
    """Divide partial variances by ``V`` (0 where ``V <= floor``): ``S1, ST[, S2]``."""
    V = p["V"]
    alive = V > floor
    den = np.where(alive, V, 1.0)
    out = {"S1": np.where(alive, p["Vi"] / den, 0.0), "ST": np.where(alive, p["VT"] / den, 0.0)}
    if "Vij" in p:
        out["S2"] = np.where(alive, p["Vij"] / den, 0.0)
    return out


def _ci(boot: np.ndarray, level: float) -> np.ndarray:
    a = 0.5 * (1.0 - level)
    return np.quantile(boot, [a, 1.0 - a], axis=0)


def bootstrap_stats(fA, fB, fAB, fBA, estimator, prod, floor, n_boot, rng,
                    keys=("S1", "ST", "S2")) -> dict[str, np.ndarray]:
    """Stacked ``(n_boot, ...)`` normalised statistics over resampled rows."""
    N = len(fA)
    acc: dict[str, list[np.ndarray]] = {}
    for _ in range(n_boot):
        idx = rng.integers(N, size=N)
        p = partial_variances(fA[idx], fB[idx], fAB[:, idx],
                              None if fBA is None else fBA[:, idx], estimator, prod)
        s = normalise(p, floor)
        for k in keys:
            if k in s:
                acc.setdefault(k, []).append(s[k])
    return {k: np.stack(v) for k, v in acc.items()}


def clean_blocks(blocks: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int, int]:
    """Drop the row tuples with any non-finite output; return ``(blocks, n_failed, n_dropped)``.

    ``n_failed`` counts non-finite rows over all blocks, ``n_dropped`` the discarded tuples."""
    A = blocks["A"]
    N = len(A)
    ok = np.ones(N, bool)
    n_failed = 0
    for k, v in blocks.items():
        arr = v if k in ("AB", "BA") else v[None]
        bad = ~np.all(np.isfinite(arr.reshape(arr.shape[0], N, -1)), axis=2)  # (nb, N)
        n_failed += int(bad.sum())
        ok &= ~bad.any(0)
    if ok.sum() < 8:
        raise ValueError(f"only {int(ok.sum())} of {N} row tuples have finite outputs")
    n_dropped = int(N - ok.sum())
    if n_dropped:
        blocks = {k: (v[:, ok] if k in ("AB", "BA") else v[ok]) for k, v in blocks.items()}
    return blocks, n_failed, n_dropped


def _space(d: int, names: list[str] | None) -> ParamSpace:
    names = names or [f"x{i}" for i in range(d)]
    return ParamSpace(tuple(Param(n, Uniform(0.0, 1.0)) for n in names))


def _blocks_from_stacked(Y: np.ndarray, N: int, d: int, second_order: bool) -> dict:
    lay = SaltelliLayout(N, d, second_order)
    return lay.split(np.asarray(Y, dtype=float))


def _result_from_blocks(blocks, names, estimator, n_boot, level, rng, n_eval, n_failed,
                        n_dropped, N_req) -> SobolResult:
    fA, fB, fAB = blocks["A"], blocks["B"], blocks["AB"]
    fBA = blocks.get("BA")
    p = partial_variances(fA, fB, fAB, fBA, estimator)
    floor = _REL_FLOOR * p["m0"] ** 2
    s = normalise(p, floor)
    kw: dict[str, Any] = {}
    if n_boot > 0:
        b = bootstrap_stats(fA, fB, fAB, fBA, estimator, _mean_prod, floor, n_boot, rng)
        kw.update(S1_ci=_ci(b["S1"], level), ST_ci=_ci(b["ST"], level),
                  S1_std=b["S1"].std(0, ddof=1), ST_std=b["ST"].std(0, ddof=1))
        if "S2" in b:
            kw["S2_ci"] = _ci(b["S2"], level)
    return SobolResult(tuple(names), s["S1"], s["ST"], S2=s.get("S2"), variance=p["V"],
                       mean=p["m0"], N=len(fA), N_dropped=n_dropped, n_eval=n_eval,
                       n_failed=n_failed, estimator=estimator, level=level, n_boot=n_boot,
                       **kw)


def sobol_from_blocks(blocks: dict[str, np.ndarray], names: list[str] | None = None,
                      estimator: str = "saltelli", n_boot: int = 200, level: float = 0.95,
                      rng: np.random.Generator | None = None,
                      n_eval: int | None = None) -> SobolResult:
    """Indices from a dict ``{"A": (N,...), "B": (N,...), "AB": (d,N,...)[, "BA": (d,N,...)]}``
    as returned by ``SaltelliLayout.split`` (NaN rows are dropped tuple-wise)."""
    N_req = len(blocks["A"])
    d = len(blocks["AB"])
    nb = 2 + d + (d if "BA" in blocks else 0)
    blocks = {k: np.asarray(v, dtype=float) for k, v in blocks.items()}
    blocks, n_failed, n_dropped = clean_blocks(blocks)
    rng = rng if rng is not None else np.random.default_rng(0)
    return _result_from_blocks(blocks, names or [f"x{i}" for i in range(d)], estimator, n_boot,
                               level, rng, nb * N_req if n_eval is None else n_eval, n_failed,
                               n_dropped, N_req)


def sobol_from_samples(Y: np.ndarray, d: int, second_order: bool = False,
                       names: list[str] | None = None, **kw) -> SobolResult:
    """Indices from outputs ``Y (N*n_blocks, ...)`` of a stacked Saltelli design (rows in the
    ``SaltelliLayout`` order), e.g. produced by a ``Study`` with ``SaltelliMatrices``; the
    expensive model is not re-run.  Extra keywords as in :func:`sobol_from_blocks`."""
    Y = np.asarray(Y, dtype=float)
    nb = SaltelliLayout(1, d, second_order).n_blocks
    if len(Y) % nb or len(Y) == 0:
        raise ValueError(f"number of rows must be a positive multiple of {nb}")
    return sobol_from_blocks(_blocks_from_stacked(Y, len(Y) // nb, d, second_order), names, **kw)


def sobol_from_dataset(ds, output: str, second_order: bool = False, **kw) -> SobolResult:
    """As :func:`sobol_from_samples` for a ``Dataset`` whose rows follow the Saltelli layout.

    ``output`` is a scalar or field name; failed rows already hold NaN (Dataset convention)."""
    if output in ds.scalar_names:
        Y = ds.scalars[:, ds.scalar_names.index(output)]
    elif output in ds.fields:
        Y = np.asarray(ds.fields[output])
    else:
        raise ValueError(f"unknown output {output!r}")
    return sobol_from_samples(Y, ds.space.d, second_order, names=list(ds.space.names), **kw)


def _prepare(f, d, output, names, executor):
    fn, d_obj = as_function(f, output, executor)
    d = d if d is not None else d_obj
    if d is None:
        raise ValueError("dimension d is required for a plain callable")
    if names is None and hasattr(f, "space"):
        names = list(f.space.names)
    return fn, int(d), names


def sobol(f, d: int | None, N: int, rng: np.random.Generator, second_order: bool = False,
          estimator: str = "saltelli", n_boot: int = 200, level: float = 0.95,
          output: str | int | None = None, names: list[str] | None = None,
          base: str = "sobol", executor: Any = None) -> SobolResult:
    """Sobol indices of ``f`` (Model / Surrogate / callable on the unit cube) with ``N (d+2)``
    evaluations (``N (2d+2)`` with ``second_order``).  ``N`` a power of two is best for
    ``base="sobol"``.  ``d`` may be ``None`` when ``f`` knows its dimension.  Returns a
    :class:`SobolResult`; see the module docstring for estimators and failure handling."""
    fn, d, names = _prepare(f, d, output, names, executor)
    U = SaltelliMatrices(second_order, base).generate(
        _space(d, names), SaltelliLayout(N, d, second_order).n_total, rng)
    Y = np.asarray(fn(U), dtype=float)
    return sobol_from_samples(Y, d, second_order, names=names, estimator=estimator,
                              n_boot=n_boot, level=level, rng=rng)


def sobol_convergence(f, d: int | None, N: int, rng: np.random.Generator,
                      n_steps: int = 6, N_min: int = 64, estimator: str = "saltelli",
                      n_boot: int = 100, level: float = 0.95, output: str | int | None = None,
                      names: list[str] | None = None, base: str = "sobol",
                      executor: Any = None) -> SobolConvergence:
    """Indices versus ``N`` from ONE design of size ``N``: for ``N_k`` in a geometric grid
    from ``N_min`` to ``N`` the first ``N_k`` rows of every block are used (nested subsets, so
    the cost is that of the largest design)."""
    fn, d, names = _prepare(f, d, output, names, executor)
    U = SaltelliMatrices(False, base).generate(_space(d, names), N * (d + 2), rng)
    Y = np.asarray(fn(U), dtype=float)
    blocks = _blocks_from_stacked(Y, N, d, False)
    Ns = np.unique(np.round(np.geomspace(min(N_min, N), N, n_steps)).astype(int))
    res = []
    for n in Ns:
        sub = {"A": blocks["A"][:n], "B": blocks["B"][:n], "AB": blocks["AB"][:, :n]}
        res.append(sobol_from_blocks(sub, names, estimator, n_boot, level, rng,
                                     n_eval=int(n) * (d + 2)))
    ci = n_boot > 0
    return SobolConvergence(
        tuple(res[0].names), Ns, np.array([r.n_eval for r in res]),
        np.stack([r.S1 for r in res]), np.stack([r.ST for r in res]),
        np.stack([r.S1_ci for r in res]) if ci else None,
        np.stack([r.ST_ci for r in res]) if ci else None, tuple(res))


def pce_sobol(U: np.ndarray | Any, Y: np.ndarray | None = None, degree: int = 5,
              output: str | None = None, basis: str | list[str] | None = None,
              names: list[str] | None = None, **pce_kwargs) -> SobolResult:
    """Analytic Sobol indices of a fitted ``PolynomialChaos`` (sum of squared orthonormal
    coefficients over the multi-indices involving / only involving input ``i``).

    Call as ``pce_sobol(U, Y, degree=...)`` (unit-cube design, rows with non-finite ``Y``
    dropped and counted) or ``pce_sobol(dataset, output="y")`` (valid rows only; basis
    ``hermite`` for ``Normal`` parameters else ``legendre``).  Extra keywords go to
    ``PolynomialChaos`` (e.g. ``q=0.75`` hyperbolic truncation, ``method="lars"``).  No bootstrap
    intervals (``S1_ci`` is ``None``); the fitted model is not stored.  Second order is not
    available analytically (see DECISIONS: known gap)."""
    if Y is None:  # Dataset
        ds = U
        if output is None:
            raise ValueError("output= is required with a Dataset")
        if output in ds.scalar_names:
            Y = ds.scalars[:, ds.scalar_names.index(output)]
        else:
            raise ValueError("PCE route needs a scalar output name")
        ok = ds.valid()
        U = ds.U
        names = names or list(ds.space.names)
        if basis is None:
            basis = ["hermite" if isinstance(p.dist, Normal) else "legendre"
                     for p in ds.space.params]
        Y = np.asarray(Y, float)
        U = np.asarray(U, float)
        ok = ok & np.all(np.isfinite(Y.reshape(len(Y), -1)), axis=1)
    else:
        U, Y = np.asarray(U, float), np.asarray(Y, float)
        ok = np.all(np.isfinite(Y.reshape(len(Y), -1)), axis=1)
    n_failed = int((~ok).sum())
    U, Y = U[ok], Y[ok]
    d = U.shape[1]
    if Y.ndim > 2:
        raise ValueError("PCE route supports scalar or (n, m) outputs; reduce fields first")
    pce = PolynomialChaos(degree, basis or "legendre", **pce_kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pce.fit(U, Y)
    s = pce.sobol()
    S1, ST = (np.asarray(s["S1"]).T, np.asarray(s["ST"]).T)  # (d,) or (d, m)
    mom = pce.moments()
    ok_var = np.asarray(mom["variance"]) > 0
    S1 = np.where(ok_var, np.nan_to_num(S1), 0.0)
    ST = np.where(ok_var, np.nan_to_num(ST), 0.0)
    return SobolResult(tuple(names or [f"x{i}" for i in range(d)]), S1, ST,
                       variance=np.asarray(mom["variance"]), mean=np.asarray(mom["mean"]),
                       N=len(U), n_eval=len(U) + n_failed, n_failed=n_failed,
                       estimator="pce")
