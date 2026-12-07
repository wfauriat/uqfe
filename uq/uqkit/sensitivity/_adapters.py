"""Adapters turning a ``Model``, a ``Surrogate`` or a plain callable into ``f(U) -> Y``.

All sensitivity methods work on the unit cube: ``f`` maps ``U (n, d)`` in ``[0,1]^d`` to ``Y``
of shape ``(n,)``, ``(n, m)`` or ``(n, *sample_shape)`` (fields).  Failed model runs become NaN
rows (the status column of a ``Dataset`` is the persistent record; here we only count them).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from uqkit.core.results import Status

__all__ = ["ModelFunction", "as_function"]


class ModelFunction:
    """Callable ``U -> Y`` evaluating ``model`` at ``model.space.from_unit(U)``.

    ``output`` is a scalar name or a field name (default: the only scalar, else the only
    field).  A run that raises, has ``status != OK``, lacks the output or returns non-finite
    values yields a NaN row; ``n_calls`` / ``n_failed`` count them.  ``executor`` (anything with
    ``map(fn, items) -> list``) is optional.
    """

    def __init__(self, model: Any, output: str | None = None, executor: Any = None) -> None:
        self.model, self.executor = model, executor
        scal, fld = list(model.scalar_names), dict(model.field_specs)
        if output is None:
            if len(scal) == 1 and not fld:
                output = scal[0]
            elif not scal and len(fld) == 1:
                output = next(iter(fld))
            else:
                raise ValueError(f"specify output= among scalars {scal} / fields {list(fld)}")
        if output not in scal and output not in fld:
            raise ValueError(f"unknown output {output!r}; scalars {scal}, fields {list(fld)}")
        self.output, self.is_field = output, output in fld
        self.spec = fld.get(output)
        self.d = model.space.d
        self.n_calls = 0
        self.n_failed = 0

    @property
    def sample_shape(self) -> tuple[int, ...]:
        return self.spec.sample_shape if self.is_field else ()

    def _value(self, res: Any) -> np.ndarray | None:
        if res is None or res.status != Status.OK:
            return None
        v = res.fields.get(self.output) if self.is_field else res.scalars.get(self.output)
        if v is None:
            return None
        v = np.asarray(v, dtype=float)
        if v.shape != self.sample_shape or not np.all(np.isfinite(v)):
            return None
        return v

    def _safe(self, theta: np.ndarray) -> Any:
        try:
            return self.model.evaluate(theta)
        except Exception:  # noqa: BLE001 - failure is data
            return None

    def __call__(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        theta = self.model.space.from_unit(U)
        if self.executor is not None:
            try:
                results = self.executor.map(self.model.evaluate, list(theta))
            except Exception:  # noqa: BLE001
                results = [self._safe(t) for t in theta]
        else:
            results = [self._safe(t) for t in theta]
        out = np.full((len(U), *self.sample_shape), np.nan)
        for i, r in enumerate(results):
            v = self._value(r)
            if v is None:
                self.n_failed += 1
            else:
                out[i] = v
        self.n_calls += len(U)
        return out


def as_function(obj: Any, output: str | int | None = None,
                executor: Any = None) -> tuple[Callable[[np.ndarray], np.ndarray], int | None]:
    """Return ``(f, d)`` for a ``Model`` (has ``evaluate``/``space``), a ``FieldSurrogate``
    (``predict_field``), a ``Surrogate`` (``predict``) or a plain callable; ``d`` is ``None``
    when the object does not know its dimension.  For surrogates an integer ``output`` selects a
    column of a multi-output prediction."""
    if hasattr(obj, "evaluate") and hasattr(obj, "space"):
        mf = ModelFunction(obj, output if isinstance(output, str) or output is None else None,
                           executor)
        return mf, mf.d
    if hasattr(obj, "predict_field"):
        fn: Callable[[np.ndarray], np.ndarray] = lambda U: np.asarray(  # noqa: E731
            obj.predict_field(U), dtype=float)
    elif hasattr(obj, "predict"):
        def fn(U: np.ndarray) -> np.ndarray:
            Y = np.asarray(obj.predict(U), dtype=float)
            return Y[:, output] if isinstance(output, int) and Y.ndim == 2 else Y
    elif callable(obj):
        fn = lambda U: np.asarray(obj(U), dtype=float)  # noqa: E731
    else:
        raise TypeError("expected a Model, a Surrogate or a callable")
    d = getattr(obj, "d_", None)
    return fn, (int(d) if d is not None else None)
