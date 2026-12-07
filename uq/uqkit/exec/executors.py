"""Executors: map a function over items, results returned in input order."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

__all__ = ["Executor", "SerialExecutor", "LocalPoolExecutor", "THREAD_ENV_VARS"]

T = TypeVar("T")
R = TypeVar("R")

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


@runtime_checkable
class Executor(Protocol):
    """``map(fn, items)`` returns ``[fn(x) for x in items]`` (same order); ``n_workers`` hint."""

    n_workers: int

    def map(self, fn: Callable[[T], R], items: Sequence[T]) -> list[R]: ...


class SerialExecutor:
    """Runs everything in the calling process."""

    n_workers = 1

    def map(self, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
        return [fn(x) for x in items]

    def close(self) -> None:
        pass

    def __enter__(self) -> SerialExecutor:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _init_worker(blas_threads: int) -> None:
    for v in THREAD_ENV_VARS:
        os.environ[v] = str(blas_threads)


class LocalPoolExecutor:
    """Local process pool with the ``spawn`` start method.

    Workers run with BLAS/OpenMP threads limited to ``blas_threads`` (default 1): the variables
    are set in the parent while the workers start (spawned children inherit them *before*
    importing numpy) and again inside each worker.  The pool is created on first use and reused;
    use as a context manager or call :meth:`close`.  ``fn`` and the items must be picklable.
    Exceptions raised by ``fn`` propagate (``Study`` wraps model calls so that model errors become
    ``Status.OTHER`` results instead).
    """

    def __init__(self, workers: int | None = None, blas_threads: int = 1) -> None:
        self.n_workers = int(workers or os.cpu_count() or 1)
        self.blas_threads = int(blas_threads)
        self._pool: Any = None

    def _ensure(self) -> Any:
        if self._pool is None:
            saved = {v: os.environ.get(v) for v in THREAD_ENV_VARS}
            for v in THREAD_ENV_VARS:
                os.environ[v] = str(self.blas_threads)
            try:
                self._pool = mp.get_context("spawn").Pool(
                    self.n_workers, initializer=_init_worker, initargs=(self.blas_threads,))
            finally:
                for v, old in saved.items():
                    if old is None:
                        os.environ.pop(v, None)
                    else:
                        os.environ[v] = old
        return self._pool

    def map(self, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
        items = list(items)
        if not items:
            return []
        chunk = max(1, len(items) // (4 * self.n_workers))
        return self._ensure().map(fn, items, chunksize=chunk)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> LocalPoolExecutor:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
