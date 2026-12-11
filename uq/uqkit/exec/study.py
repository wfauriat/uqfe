"""``Study``: resumable execution of a design on a model, persisted chunk by chunk."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from uqkit.core.dataset import Dataset, SchemaMismatchError
from uqkit.core.hashing import config_hash
from uqkit.core.model import Design, Model
from uqkit.core.params import ParamSpace
from uqkit.core.results import Result, Status
from uqkit.core.store import DatasetStore
from uqkit.exec.executors import Executor, supports_on_done

__all__ = ["Study", "ConfigMismatchError", "model_config", "evaluate_safely"]

CODE_VERSION = "uqkit-0.1.0"


class ConfigMismatchError(RuntimeError):
    """The store was created by a different model/design/seed configuration."""


def model_config(model: Model) -> dict[str, Any]:
    """Configuration identity of a model: space, outputs, field specs (with weight digests),
    fidelity, class name and, if present, the model's own ``config()``."""
    own = model.config() if hasattr(model, "config") else None
    return {"class": f"{type(model).__module__}.{type(model).__qualname__}",
            "space": model.space.to_config(), "scalar_names": list(model.scalar_names),
            "fields": {k: [s.to_config(), s.fingerprint()]
                       for k, s in sorted(model.field_specs.items())},
            "fidelity": int(model.fidelity), "config": own}


def _design_config(design: Design) -> dict[str, Any]:
    own = design.config() if hasattr(design, "config") else None
    return {"class": f"{type(design).__module__}.{type(design).__qualname__}", "config": own}


class _EvalTask:
    """Picklable per-item task: evaluate, time, stamp metadata; exceptions become results."""

    def __init__(self, model: Model, chash: str) -> None:
        self.model, self.chash = model, chash

    def __call__(self, theta: np.ndarray) -> Result:
        t0 = time.perf_counter()
        try:
            res = self.model.evaluate(np.asarray(theta, dtype=float))
            if not isinstance(res, Result):
                raise TypeError(f"evaluate returned {type(res).__name__}, expected Result")
        except Exception as exc:  # noqa: BLE001 - failure is data
            res = Result.failed(Status.OTHER, f"{type(exc).__name__}: {exc}")
        if np.isnan(res.cost):
            res.cost = time.perf_counter() - t0
        res.meta.setdefault("config_hash", self.chash)
        res.meta.setdefault("code_version", CODE_VERSION)
        return res


def evaluate_safely(model: Model, theta: np.ndarray) -> Result:
    """Evaluate ``model`` at ``theta`` the way ``Study`` does (exceptions -> ``Status.OTHER``)."""
    return _EvalTask(model, "")(theta)


class Study:
    """Run ``design`` points through ``model``, persisting to ``store`` after every chunk.

    The unit-cube plan is generated once (seeded) and stored; rows already in the store are
    never recomputed, so ``run`` after a crash (or with a larger ``n``) continues where it
    stopped.  A different model/design/seed configuration raises ``ConfigMismatchError``.
    ``chunk_size`` bounds the work lost on a crash (default ``max(8, 4 * workers)``).

    Role subsets: ``space`` (e.g. ``model.space.select(Role.UNCERTAIN)``) and/or ``fixed``
    (``{name: value}``) restrict the study to a sub-space; the other parameters take their
    ``fixed`` value, else their ``nominal`` (see ``ParamSpace.embed``).  With only ``fixed``
    given, the study space is the model space minus the fixed names.  The stored dataset lives
    in the study (sub-)space.
    """

    def __init__(self, model: Model, design: Design, store, seed: int = 0,
                 chunk_size: int | None = None, space: ParamSpace | None = None,
                 fixed: dict[str, float] | None = None) -> None:
        self.model, self.design, self.seed = model, design, int(seed)
        self.fixed = {k: float(v) for k, v in (fixed or {}).items()}
        if space is None:
            keep = tuple(p for p in model.space.params if p.name not in self.fixed)
            space = ParamSpace(keep, {g: s for g, s in model.space.field_inputs.items()
                                      if any(p.group == g for p in keep)})
        self.space = space
        model.space.embed(np.zeros(space.d), space, self.fixed)  # fail early if under-specified
        self.store = DatasetStore(Path(store))
        self.chunk_size = chunk_size
        self.config_hash = config_hash({"model": model_config(model),
                                        "design": _design_config(design), "seed": self.seed,
                                        "space": self.space.to_config(), "fixed": self.fixed})

    def _template(self) -> Dataset:
        m = self.model
        return Dataset(self.space, m.scalar_names, m.field_specs,
                       meta={"code_version": CODE_VERSION, "config_hash": self.config_hash})

    def _open(self) -> None:
        if not self.store.exists():
            self.store.create(self._template(), extra={"config_hash": self.config_hash,
                                                       "seed": self.seed})
            return
        stored = self.store.extra().get("config_hash")
        if stored != self.config_hash:
            raise ConfigMismatchError(
                f"store {self.store.path} was created with config {stored}, "
                f"current config is {self.config_hash}")
        self.store.schema().check_compatible(self._template())

    def open(self) -> None:
        """Create the store (or check it against this configuration) without running anything.

        ``run`` does this itself; call it earlier to have the store, and metadata written
        next to it, exist before the first run finishes.  Raises ``ConfigMismatchError`` for
        a store made with another configuration.
        """
        self._open()

    def _extend_plan(self, n: int) -> np.ndarray:
        plan = self.store.load_plan()
        have = 0 if plan is None else len(plan)
        if have < n:
            rng = np.random.default_rng([self.seed, have])
            new = np.asarray(self.design.generate(self.space, n - have, rng,
                                                  existing=plan), dtype=float)
            if new.shape != (n - have, self.space.d) or np.any(new < 0) or np.any(new > 1):
                raise ValueError(f"design returned shape {new.shape} / values outside [0,1]")
            plan = new if plan is None else np.concatenate([plan, new])
            self.store.save_plan(plan)
        assert plan is not None
        return plan

    def run(self, executor: Executor, n: int, compact: bool = True,
            progress=None, progress_per_run: bool = False) -> Dataset:
        """Ensure the store holds at least ``n`` rows; return the full dataset.

        Only the rows missing from the store are evaluated.  With ``compact`` the segments are
        merged at the end so the returned dataset is memory-mapped.  If ``progress`` is given,
        ``progress(done, n)`` is called after each appended chunk (``done`` = rows stored).  With
        ``progress_per_run=True`` it is called instead each time one more evaluation completes
        (``done`` = rows evaluated; rows are still stored chunk by chunk), provided the executor's
        ``map`` accepts ``on_done``; otherwise it falls back to once per chunk.
        """
        if n < 0:
            raise ValueError("n must be >= 0")
        self._open()
        plan = self._extend_plan(n)
        done = self.store.n_rows
        chunk = self.chunk_size or max(8, 4 * int(getattr(executor, "n_workers", 1)))
        task = _EvalTask(self.model, self.config_hash)
        for lo in range(done, n, chunk):
            hi = min(lo + chunk, n)
            U = plan[lo:hi]
            thetas = self.space.from_unit(U)
            full = self.model.space.embed(thetas, self.space, self.fixed)
            per_run = progress is not None and progress_per_run and supports_on_done(executor)
            if per_run:
                results = executor.map(task, list(full),
                                        on_done=lambda k, lo=lo: progress(lo + k, n))
            else:
                results = executor.map(task, list(full))
            part = self._template()
            part.append(thetas, results, U=U, fidelity=int(self.model.fidelity))
            self.store.append(part)
            if progress is not None and not per_run:
                progress(hi, n)
        if compact:
            self.store.compact()
        return self.store.load(mmap=True)

    def load(self, mmap: bool = True) -> Dataset:
        """Load the dataset stored so far."""
        if not self.store.exists():
            raise SchemaMismatchError("store is empty: call run() first")
        return self.store.load(mmap=mmap)
