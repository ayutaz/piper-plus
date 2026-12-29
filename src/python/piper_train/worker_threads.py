"""Thread counts of the numerical libraries inside preprocessing workers.

The dataset tools start one worker process per core by default. Each worker's
numerical libraries (torch's intra-op pool, the BLAS that numpy / scipy load,
OpenMP, numexpr, an onnxruntime session) would otherwise start one thread per
core as well, so N workers ran N x N threads: on a 96-core machine
``piper_train.preprocess`` reached a load average of 3,200 and advanced 12
utterances a second.

With two or more workers, every worker uses one thread per library:

* the parent sets the thread environment variables the user did not set to
  ``1`` while it starts the workers (:func:`worker_thread_env`), so libraries
  that read them when they load (OpenBLAS, MKL, OpenMP, Accelerate, numexpr)
  start single-threaded in ``spawn`` / ``forkserver`` workers;
* each worker calls :func:`limit_worker_threads` first, which sets the same
  defaults in its own environment (libraries imported later read them),
  calls ``torch.set_num_threads`` and, when ``threadpoolctl`` is installed,
  limits the BLAS / OpenMP pools already loaded (``fork`` workers inherit the
  parent's libraries, which read the environment before it was set);
* onnxruntime sessions created in the worker take
  :func:`ort_intra_op_threads` as ``intra_op_num_threads``.

A value the user set in one of the environment variables is kept: the worker
uses it instead of 1. ``PIPER_PLUS_INTRA_THREADS`` sets the onnxruntime
threads. With one worker nothing changes.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any


THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# onnxruntime has no standard variable; the runtimes read this one.
ORT_THREADS_ENV = "PIPER_PLUS_INTRA_THREADS"

# threadpoolctl ``internal_api`` -> the variable whose value it follows.
_POOL_ENV = {
    "openmp": "OMP_NUM_THREADS",
    "openblas": "OPENBLAS_NUM_THREADS",
    "mkl": "MKL_NUM_THREADS",
    "blis": "OMP_NUM_THREADS",
}

_limited = False


def _limits(num_workers: int | None) -> bool:
    return num_workers is not None and num_workers > 1


def _env_threads(name: str, default: int = 1) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value >= 1 else default


@contextlib.contextmanager
def worker_thread_env(num_workers: int | None) -> Iterator[None]:
    """Set the unset thread variables to ``1`` while the workers start.

    Wrap the code that creates the worker processes (the pool's ``with``
    block, or the ``Process.start()`` calls). The parent's environment is
    restored on exit; libraries the parent already loaded are not affected.
    With fewer than two workers this does nothing.
    """
    if not _limits(num_workers):
        yield
        return
    added = [name for name in THREAD_ENV_VARS if name not in os.environ]
    for name in added:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name in added:
            os.environ.pop(name, None)


def limit_worker_threads(num_workers: int | None) -> None:
    """Use one thread per numerical library in this worker process.

    Call it first in the worker (the pool initializer, or the start of the
    ``Process`` target). A thread variable the user set keeps its value.
    With fewer than two workers this does nothing.
    """
    global _limited  # noqa: PLW0603
    if not _limits(num_workers):
        return
    for name in THREAD_ENV_VARS:
        os.environ.setdefault(name, "1")
    _limited = True

    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(_env_threads("OMP_NUM_THREADS"))
        # Allowed only once and before any inter-op work; a fork worker may
        # inherit a pool that already started.
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)

    try:
        import threadpoolctl  # noqa: PLC0415 — optional
    except ImportError:
        return
    # Select by internal_api: a dict passed to threadpool_limits(limits=...)
    # is matched against library prefixes ("libscipy_openblas") and user APIs
    # ("blas", "openmp") only, so a key like "openblas" is silently ignored.
    controller = threadpoolctl.ThreadpoolController()
    for internal_api, var in _POOL_ENV.items():
        selected = controller.select(internal_api=internal_api)
        if selected.lib_controllers:
            # Not used as a context manager: nothing restores the limits, so
            # they stay for the worker's life.
            selected.limit(limits=_env_threads(var))


def ort_intra_op_threads() -> int | None:
    """``intra_op_num_threads`` for an onnxruntime session in this process.

    ``None`` (keep onnxruntime's default) unless :func:`limit_worker_threads`
    limited this process; then ``PIPER_PLUS_INTRA_THREADS`` or 1.
    """
    if not _limited:
        return None
    return _env_threads(ORT_THREADS_ENV)


def _initialize(
    num_workers: int | None,
    initializer: Callable[..., object] | None,
    initargs: tuple[Any, ...],
) -> None:
    limit_worker_threads(num_workers)
    if initializer is not None:
        initializer(*initargs)


def pool_initializer(
    num_workers: int | None,
    initializer: Callable[..., object] | None = None,
    initargs: Sequence[Any] = (),
) -> Callable[[], None]:
    """An ``initializer`` for ``multiprocessing.Pool`` / ``ProcessPoolExecutor``.

    It calls :func:`limit_worker_threads` and then ``initializer(*initargs)``.
    Pass it as ``initializer=`` without ``initargs``. The result pickles, so it
    works with every start method.
    """
    return functools.partial(_initialize, num_workers, initializer, tuple(initargs))


@contextlib.contextmanager
def process_pool(
    max_workers: int,
    initializer: Callable[..., object] | None = None,
    initargs: Sequence[Any] = (),
) -> Iterator[ProcessPoolExecutor]:
    """A ``ProcessPoolExecutor`` whose workers use one thread per library.

    :func:`worker_thread_env` around the pool plus :func:`pool_initializer`
    (which then calls ``initializer(*initargs)``). With one worker the pool is
    the same as ``ProcessPoolExecutor(max_workers=1, ...)``.
    """
    with (
        worker_thread_env(max_workers),
        ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=pool_initializer(max_workers, initializer, initargs),
        ) as executor,
    ):
        yield executor
