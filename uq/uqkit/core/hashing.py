"""Canonical JSON and configuration hashing.

``config_hash(obj)`` is the sha256 of a *canonical* JSON rendering of ``obj``: sorted keys, no
whitespace, numpy values converted to Python, arrays replaced by a digest of their bytes,
non-finite floats tagged as strings.  Objects exposing ``to_config()`` are rendered through it.
Note: ``1`` and ``1.0`` hash differently (ints stay ints); pass floats consistently.
"""

from __future__ import annotations

import enum
import hashlib
import json
from typing import Any

import numpy as np

__all__ = ["canonical_json", "config_hash", "array_digest", "to_jsonable"]


def array_digest(a: Any) -> str:
    """Return a sha256 hex digest of dtype, shape and C-ordered bytes of ``a``."""
    a = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def to_jsonable(obj: Any, *, inline_arrays: bool = False) -> Any:
    """Convert ``obj`` to plain JSON types (dict/list/str/int/float/bool/None).

    Arrays become ``{"__ndarray__": digest, "shape": ..., "dtype": ...}`` unless
    ``inline_arrays`` is true (then nested lists, used for small stored metadata).
    """
    rec = lambda o: to_jsonable(o, inline_arrays=inline_arrays)  # noqa: E731
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return {"__enum__": type(obj).__name__, "value": rec(obj.value)}
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if np.isnan(f):
            return "__nan__"
        if np.isinf(f):
            return "__inf__" if f > 0 else "__-inf__"
        return f
    if isinstance(obj, np.ndarray):
        if inline_arrays:
            return rec(obj.tolist())
        return {"__ndarray__": array_digest(obj), "shape": list(obj.shape), "dtype": obj.dtype.str}
    if hasattr(obj, "to_config"):
        return rec(obj.to_config())
    if isinstance(obj, dict):
        return {str(k): rec(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rec(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((rec(v) for v in obj), key=repr)
    raise TypeError(f"cannot canonicalise object of type {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Canonical JSON string of ``obj`` (see module docstring)."""
    return json.dumps(
        to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def config_hash(obj: Any) -> str:
    """sha256 hex digest of :func:`canonical_json` of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
