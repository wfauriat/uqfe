"""Forward maps ``theta -> observations`` and synthetic-data generation.

``ForwardMap`` composes a *source* (a ``Model``, a ``Surrogate`` or a plain callable) with an
optional :class:`ObservationOperator`::

    G(theta) = H @ vec(F(theta))            theta in the CALIBRATE sub-space (physical units)

* ``Model``:     other parameters are filled by ``ParamSpace.embed`` (``fixed``, then ``nominal``).
* ``Surrogate``: inputs are unit-cube coordinates, ``u = space.to_unit(embed(theta))``; with
  ``predict(return_std=True)`` the predictive std is propagated through ``H`` as
  ``var(G_i) = sum_j H_ij^2 var(F_j)`` (diagonal approximation: output correlations ignored).
* callable:      ``f(theta_full) -> array`` (flattened internally).

Jacobians ``dG/dtheta`` are analytic when the source provides them (``model.gradient``,
``surrogate.gradient`` with the chain rule ``du/dtheta = pdf(theta)``, or a user ``jacobian``),
else central finite differences with step ``6e-6 * prior_scale``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import sparse

from uqkit.core import Param, ParamSpace, Role
from uqkit.core.distributions import Discrete

__all__ = ["ObservationOperator", "ForwardMap", "synthetic_data", "InverseCrimeError",
           "is_inverse_crime"]


class InverseCrimeError(ValueError):
    """Raised when synthetic data is generated with the very forward model used to invert."""


class ObservationOperator:
    """Linear observation operator ``H`` (``n_obs x n_state``, dense or scipy sparse).

    Acts on flattened outputs: ``y = H @ vec(F)``; scalar-QoI selection is ``select``.
    """

    def __init__(self, H) -> None:
        self.H = H.tocsr() if sparse.issparse(H) else np.atleast_2d(np.asarray(H, dtype=float))
        if self.H.ndim != 2:
            raise ValueError("H must be 2D")
        self._H2 = self.H.multiply(self.H).tocsr() if sparse.issparse(self.H) else self.H**2

    @classmethod
    def select(cls, indices: Sequence[int], n_state: int) -> ObservationOperator:
        """Pick the entries ``indices`` of the flattened state (scalar-QoI / sensor selection)."""
        idx = np.asarray(indices, dtype=int)
        H = sparse.csr_matrix((np.ones(idx.size), (np.arange(idx.size), idx)),
                              shape=(idx.size, n_state))
        return cls(H)

    @property
    def shape(self) -> tuple[int, int]:
        return self.H.shape

    def apply(self, X: np.ndarray) -> np.ndarray:
        """``(N, n_state) -> (N, n_obs)``."""
        return np.asarray(self.H @ np.asarray(X, dtype=float).T).T

    def apply_var(self, V: np.ndarray) -> np.ndarray:
        """Diagonal variance propagation ``(N, n_state) -> (N, n_obs)`` using ``H*H``."""
        return np.asarray(self._H2 @ np.asarray(V, dtype=float).T).T

    def apply_jac(self, J: np.ndarray) -> np.ndarray:
        """``H @ J`` for ``J`` of shape ``(n_state, k)``."""
        return np.asarray(self.H @ J)


def _prior_scale(p: Param) -> float:
    s = 0.5 * float(p.dist.ppf(0.8413447) - p.dist.ppf(0.1586553))
    return s if s > 0 else 1.0


class ForwardMap:
    """``theta`` (CALIBRATE sub-space, physical) -> observation vector; see module docstring.

    Parameters
    ----------
    source : Model | Surrogate | callable.
    space : the parameter space the source is defined on (default ``source.space`` for models).
    output : model outputs to use (scalar names / field names, in this order); default all
        scalars then all fields.
    operator : optional :class:`ObservationOperator` (or a matrix) applied to the flattened output.
    fixed : values of the non-calibrated parameters (else their ``nominal``).
    jacobian : optional callable ``theta_full -> (n_state, d_full)`` for plain callables.
    """

    def __init__(self, source: Any, space: ParamSpace | None = None, *,
                 output: str | Sequence[str] | None = None, operator=None,
                 fixed: dict[str, float] | None = None, jacobian: Callable | None = None) -> None:
        self.source = source
        if hasattr(source, "evaluate"):
            self.kind = "model"
            space = space or source.space
        elif hasattr(source, "predict") or hasattr(source, "predict_field"):
            self.kind = "surrogate"
        elif callable(source):
            self.kind = "function"
        else:
            raise TypeError("source must be a Model, a Surrogate or a callable")
        if space is None:
            raise ValueError("space is required for surrogates and plain callables")
        self.space = space
        self.calibrate_space = space.select(Role.CALIBRATE)
        if self.calibrate_space.d == 0:
            raise ValueError("no parameter with Role.CALIBRATE in the space")
        if any(isinstance(p.dist, Discrete) for p in self.calibrate_space.params):
            raise NotImplementedError("Discrete calibration parameters are not supported")
        self.fixed = dict(fixed or {})
        self._jac_user = jacobian
        if operator is not None and not isinstance(operator, ObservationOperator):
            operator = ObservationOperator(operator)
        self.operator = operator
        if self.kind == "model":
            self._outputs = self._resolve_outputs(output)
            self._n_state = self._model_n_state()
        else:
            self._outputs = None
            self._n_state = None
        if operator is not None and self._n_state is not None \
                and operator.shape[1] != self._n_state:
            raise ValueError(f"operator has {operator.shape[1]} columns, state has "
                             f"{self._n_state}")
        self._scales = np.array([_prior_scale(p) for p in self.calibrate_space.params])

    # -- model output bookkeeping ----------------------------------------------------------
    def _resolve_outputs(self, output) -> list[str]:
        m = self.source
        if output is None:
            return list(m.scalar_names) + list(m.field_specs)
        names = [output] if isinstance(output, str) else list(output)
        for n in names:
            if n not in m.scalar_names and n not in m.field_specs:
                raise ValueError(f"unknown model output {n!r}")
        return names

    def _model_n_state(self) -> int:
        m, tot = self.source, 0
        for n in self._outputs:
            if n in m.scalar_names:
                tot += 1
            else:
                sp = m.field_specs[n]
                tot += sp.n_nodes * sp.n_comp * (1 if sp.t is None else len(sp.t))
        return tot

    @property
    def n_obs(self) -> int | None:
        """Number of observations (``None`` until known for surrogates/callables w/o operator)."""
        if self.operator is not None:
            return self.operator.shape[0]
        return self._n_state

    def _full(self, theta_sub: np.ndarray) -> np.ndarray:
        return self.space.embed(theta_sub, self.calibrate_space, self.fixed)

    # -- state (pre-operator) evaluation -----------------------------------------------------
    def _state(self, theta_sub: np.ndarray, want_var: bool):
        T = np.atleast_2d(theta_sub)
        full = np.atleast_2d(self._full(T))
        if self.kind == "surrogate":
            return self._surrogate_state(full, want_var)
        rows = []
        for th in full:
            if self.kind == "model":
                res = self.source.evaluate(th)
                ok = res.ok
                if ok:
                    try:
                        parts = [np.atleast_1d(res.scalars[n]) if n in self.source.scalar_names
                                 else np.asarray(res.fields[n], dtype=float).reshape(-1)
                                 for n in self._outputs]
                        v = np.concatenate(parts)
                    except KeyError:
                        ok = False
                if not ok:
                    v = np.full(self._n_state, np.nan)
            else:
                v = np.asarray(self.source(th), dtype=float).reshape(-1)
            rows.append(v)
        X = np.vstack(rows)
        if self._n_state is None:
            self._n_state = X.shape[1]
        return X, None

    def _surrogate_state(self, full: np.ndarray, want_var: bool):
        U = self.space.to_unit(full)
        s = self.source
        fn = s.predict_field if hasattr(s, "predict_field") else s.predict
        out = None
        if want_var:
            try:
                out = fn(U, return_std=True)
            except (ValueError, TypeError):
                out = None
        if out is None:
            mean, var = fn(U), None
        else:
            mean, std = out
            var = np.asarray(std, dtype=float).reshape(U.shape[0], -1) ** 2
        mean = np.asarray(mean, dtype=float).reshape(U.shape[0], -1)
        self._n_state = mean.shape[1]
        return mean, var

    @property
    def has_variance(self) -> bool:
        """True if the source can provide a predictive std (e.g. a GP)."""
        if self.kind != "surrogate":
            return False
        probe = getattr(self, "_has_var", None)
        if probe is None:
            try:
                u = np.full((1, self.space.d), 0.5)
                fn = (self.source.predict_field if hasattr(self.source, "predict_field")
                      else self.source.predict)
                fn(u, return_std=True)
                probe = True
            except (ValueError, TypeError):
                probe = False
            self._has_var = probe
        return probe

    # -- public evaluation ---------------------------------------------------------------------
    def predict(self, theta_sub) -> tuple[np.ndarray, np.ndarray | None]:
        """``(mean (N, n_obs), variance (N, n_obs) or None)`` at calibrate-space ``theta_sub``."""
        X, V = self._state(np.asarray(theta_sub, dtype=float), want_var=self.kind == "surrogate")
        if self.operator is not None:
            X = self.operator.apply(X)
            V = None if V is None else self.operator.apply_var(V)
        return X, V

    def __call__(self, theta_sub) -> np.ndarray:
        """Mean observation prediction: ``(k,) -> (n_obs,)`` or ``(N, k) -> (N, n_obs)``."""
        A = np.asarray(theta_sub, dtype=float)
        if self.kind == "surrogate":
            X = self._state(A, want_var=False)[0]
            X = X if self.operator is None else self.operator.apply(X)
        else:
            X = self.predict(A)[0]
        return X[0] if A.ndim == 1 else X

    # -- Jacobian ----------------------------------------------------------------------------
    def _analytic_state_jac(self, theta_sub: np.ndarray) -> np.ndarray | None:
        """``d state / d theta_cal`` (n_state, k) if the source provides gradients, else None."""
        full = self._full(theta_sub)
        cols = [self.space.index(n) for n in self.calibrate_space.names]
        if self.kind == "function":
            if self._jac_user is None:
                return None
            return np.asarray(self._jac_user(full), dtype=float)[:, cols]
        if self.kind == "model":
            g = getattr(self.source, "gradient", None)
            if g is None:
                return None
            d = g(full)
            if not isinstance(d, dict):
                return None
            parts = [np.asarray(d[n], dtype=float).reshape(-1, self.space.d) for n in self._outputs]
            return np.vstack(parts)[:, cols]
        gfun = getattr(self.source, "gradient", None)
        if gfun is None or hasattr(self.source, "predict_field"):
            return None
        u = self.space.to_unit(full)
        G = np.asarray(gfun(u[None, :]), dtype=float)
        G = G.reshape(-1, self.space.d)[:, cols]  # (m, k) wrt u
        dudth = np.array([np.exp(p.dist.logpdf(np.array([th]))[0])
                          for p, th in zip(self.calibrate_space.params, theta_sub, strict=True)])
        return G * dudth[None, :]

    @property
    def has_analytic_jacobian(self) -> bool:
        if self.kind == "function":
            return self._jac_user is not None
        if self.kind == "model":
            return callable(getattr(self.source, "gradient", None))
        return callable(getattr(self.source, "gradient", None)) \
            and not hasattr(self.source, "predict_field")

    def jacobian(self, theta_sub) -> np.ndarray:
        """``dG/dtheta`` at one point, shape ``(n_obs, k)`` (analytic if possible, else FD)."""
        th = np.asarray(theta_sub, dtype=float).reshape(-1)
        Js = self._analytic_state_jac(th)
        if Js is not None:
            return Js if self.operator is None else self.operator.apply_jac(Js)
        k = th.size
        h = 6e-6 * self._scales
        P = np.repeat(th[None, :], 2 * k, axis=0)
        for j in range(k):
            P[j, j] += h[j]
            P[k + j, j] -= h[j]
        Y = self._mean_batch(P)
        return ((Y[:k] - Y[k:]) / (2.0 * h[:, None])).T

    def _mean_batch(self, P: np.ndarray) -> np.ndarray:
        return np.atleast_2d(self(P))


def is_inverse_crime(truth: ForwardMap, inversion: ForwardMap) -> bool:
    """True if ``truth`` and ``inversion`` are the same forward model (an *inverse crime*)."""
    a, b = truth.source, inversion.source
    if a is b:
        return True
    if truth.kind == inversion.kind == "model" and type(a) is type(b):
        ca, cb = getattr(a, "config", lambda: None)(), getattr(b, "config", lambda: None)()
        same_mesh = {k: v.mesh_id for k, v in a.field_specs.items()} \
            == {k: v.mesh_id for k, v in b.field_specs.items()}
        return ca is not None and ca == cb and a.fidelity == b.fidelity and same_mesh
    return False


def synthetic_data(truth: ForwardMap, theta_true, noise, rng: np.random.Generator, *,
                   inversion: ForwardMap | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic observations ``y = G_truth(theta*) + e``, ``e ~ noise``.

    Inverse-crime guard: ``truth`` must be a *different* forward model from the one used for the
    inversion (coarser/finer mesh, other fidelity, other discretisation); if ``inversion`` is
    given and ``is_inverse_crime(truth, inversion)`` the call raises :class:`InverseCrimeError`.
    Returns ``(y, y_clean)``.
    """
    if inversion is not None and is_inverse_crime(truth, inversion):
        raise InverseCrimeError("truth and inversion use the same forward model "
                                "(use a different mesh/fidelity to generate the data)")
    clean = np.asarray(truth(np.asarray(theta_true, dtype=float)), dtype=float).reshape(-1)
    if not np.all(np.isfinite(clean)):
        raise ValueError("truth model failed at theta_true")
    e = noise.sample(1, rng, n_obs=clean.size)[0]
    return clean + e, clean
