"""How the CLI writes the files it is asked for (output-file contract).

``docs/spec/output-file-contract.toml``: a regular path is opened only after
the synthesis, truncated and written from the start in order (no temporary
file, no rename, no seek; a symlink is followed, a mode and hard links are
kept, no parent directory is made). A name of the process's own stdout or
stderr (``[std_device]``, compared as an exact string) is not opened: the
bytes go to that fd. A failure is one stderr line,
``piper-plus: <subsystem>: <code> (<path>[: <detail>])``, with exit 1; a
synthesis that fails inside ONNX Runtime is
``piper-plus: inference: run-failed (<reason>)``.

Used by the training-side canonical (``python -m piper_train.infer_onnx``)
and the docker CLI (``docker/python-inference/inference.py --output``).
Keep in sync with ``piper_plus/output_file.py`` (the Python runtime's copy;
the runtime does not depend on ``piper_train``).
"""

from __future__ import annotations

import errno
import io
import logging
import os
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager


# [std_device]: exact strings. On Windows only "-" is stdout and stderr has
# no name.
STDOUT_NAMES_POSIX = ("-", "/dev/stdout", "/dev/fd/1", "/proc/self/fd/1")
STDERR_NAMES_POSIX = ("/dev/stderr", "/dev/fd/2", "/proc/self/fd/2")


class ErrorLine(Exception):
    """An error the CLI reports as its one ``piper-plus: ...`` stderr line."""

    def __init__(self, line: str) -> None:
        super().__init__(line)
        self.line = line


class OutputFileError(ErrorLine):
    """``piper-plus: <subsystem>: <code> (<path>[: <detail>])``."""

    def __init__(
        self, subsystem: str, code: str, path: str, detail: str | None = None
    ) -> None:
        inside = path if not detail else f"{path}: {detail}"
        super().__init__(f"piper-plus: {subsystem}: {code} ({inside})")
        self.subsystem = subsystem
        self.code = code
        self.path = path


class InferenceRunError(ErrorLine):
    """``piper-plus: inference: run-failed (<reason>)``."""

    def __init__(self, reason: str) -> None:
        reason = " ".join(reason.splitlines()) or "ONNX Runtime run failed"
        super().__init__(f"piper-plus: inference: run-failed ({reason})")


def _is_windows() -> bool:
    """Whether this is Windows. Tests replace this function, not ``os.name``:
    replacing the shared ``os.name`` makes pathlib build WindowsPath objects
    on Python 3.11 for everything else in the process until it is restored.
    """
    return os.name == "nt"


def std_stream(path: str) -> int | None:
    """1 or 2 when *path* names the process's stdout / stderr, else None."""
    if path == "-":
        return 1
    if _is_windows():
        return None
    if path in STDOUT_NAMES_POSIX:
        return 1
    if path in STDERR_NAMES_POSIX:
        return 2
    return None


def is_std_stream(path: str | os.PathLike[str] | None) -> bool:
    return path is not None and std_stream(os.fspath(path)) is not None


def carries_stderr(*paths: str | os.PathLike[str] | None) -> bool:
    """Whether one of *paths* (the start-up flags) names the process's stderr."""
    return any(p is not None and std_stream(os.fspath(p)) == 2 for p in paths)


class _NullWriter(io.TextIOBase):
    """A text stream that drops what is written to it (no file is opened)."""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)


def silence_diagnostics():
    """Stop everything but the error line from reaching stderr.

    For a run whose audio or timing goes to stderr ([std_device]
    nothing_else_on_that_stream): logging (every level) and Python warnings
    are turned off, and the returned null stream is where the CLI's own
    notices and warnings go (the model usage notice, ``Warning: ...``, the
    ``piper-plus: durations:`` line). The error line of a failed run is
    still printed, as no output is written then.
    """
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    return _NullWriter()


def _write_std(fd: int, data: bytes) -> None:
    # A reader that went away raises BrokenPipeError, which the CLI ends
    # quietly with exit 0 ([std_device] broken_pipe). Windows reports a write
    # to a pipe whose reader closed as EINVAL instead, so that becomes
    # BrokenPipeError too.
    try:
        _write_std_bytes(fd, data)
    except BrokenPipeError:
        raise
    except OSError as e:
        if _is_windows() and e.errno == errno.EINVAL:
            raise BrokenPipeError(errno.EPIPE, e.strerror) from None
        raise


def _write_std_bytes(fd: int, data: bytes) -> None:
    # Text already printed to the stream goes first, then the bytes, in
    # order, through the fd the process was given (no open, seek or
    # truncate).
    stream = sys.stdout if fd == 1 else sys.stderr
    stream.flush()
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(data)
        buffer.flush()
        return
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _nearest_existing(path: str) -> str | None:
    current = os.path.dirname(os.path.abspath(path))
    while True:
        if os.path.lexists(current):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def classify_open_error(path: str, error: OSError) -> str:
    """The contract's code ([error_line] codes) for a failed open of *path*."""
    if isinstance(error, IsADirectoryError) or os.path.isdir(path):
        # Windows reports a directory as access denied.
        return "is-directory"
    if isinstance(error, NotADirectoryError) or error.errno == errno.ENOTDIR:
        return "not-a-directory"
    if isinstance(error, PermissionError) or error.errno in (errno.EACCES, errno.EPERM):
        return "permission-denied"
    if isinstance(error, FileNotFoundError) or error.errno == errno.ENOENT:
        # A parent component that is a file is ENOENT on Windows.
        ancestor = _nearest_existing(path)
        if ancestor is not None and not os.path.isdir(ancestor):
            return "not-a-directory"
        return "parent-missing"
    return "open-failed"


def write_output(path: str | os.PathLike[str], data: bytes, subsystem: str) -> None:
    """Write the complete *data* to *path* by the contract.

    A std device name goes to its fd; any other path is opened (created if
    missing, truncated, symlink followed, mode kept), written and closed.
    Raises :class:`OutputFileError` (``subsystem`` names the flag) when the
    path cannot be opened or written, and ``BrokenPipeError`` when the
    stdout / stderr reader went away.
    """
    path_str = os.fspath(path)
    fd = std_stream(path_str)
    if fd is not None:
        _write_std(fd, data)
        return
    try:
        out = open(path_str, "wb")  # noqa: SIM115 - closed below
    except OSError as e:
        raise OutputFileError(
            subsystem, classify_open_error(path_str, e), path_str, e.strerror
        ) from None
    try:
        with out:
            out.write(data)
    except OSError as e:
        raise OutputFileError(subsystem, "write-failed", path_str, e.strerror) from None


def ensure_output_dir(path: str | os.PathLike[str]) -> None:
    """Create ``--output-dir`` with its parents ([output_dir]).

    A path that exists and is not a directory is ``not-a-directory``.
    """
    path_str = os.fspath(path)
    if os.path.exists(path_str) and not os.path.isdir(path_str):
        raise OutputFileError("output-dir", "not-a-directory", path_str)
    try:
        os.makedirs(path_str, exist_ok=True)
    except (FileExistsError, NotADirectoryError) as e:
        raise OutputFileError(
            "output-dir", "not-a-directory", path_str, e.strerror
        ) from None
    except PermissionError as e:
        raise OutputFileError(
            "output-dir", "permission-denied", path_str, e.strerror
        ) from None
    except OSError as e:
        raise OutputFileError(
            "output-dir", "open-failed", path_str, e.strerror
        ) from None


def _ort_errors() -> tuple[type[BaseException], ...]:
    try:
        from onnxruntime.capi import (  # noqa: PLC0415
            onnxruntime_pybind11_state as state,
        )
    except ImportError:
        return ()
    return tuple(
        value
        for value in vars(state).values()
        if isinstance(value, type) and issubclass(value, Exception)
    )


@contextmanager
def ort_run_failures() -> Iterator[None]:
    """Turn an ONNX Runtime error raised inside into :class:`InferenceRunError`.

    Wrap only the synthesis (``session.run``), not the model load: a model
    that cannot load is not a run failure.
    """
    errors = _ort_errors()
    try:
        yield
    except errors as e:
        raise InferenceRunError(str(e)) from None


def exit_quietly_on_closed_stream() -> None:
    """End the process with exit 0 and no message after EPIPE on a std stream.

    fd 1 and fd 2 are pointed at the null device first, so the interpreter's
    final flush finds no closed pipe either.
    """
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        for fd in (1, 2):
            try:
                os.dup2(devnull, fd)
            except OSError:
                pass  # That fd is already gone; there is nothing left to flush into it.
        os.close(devnull)
    except OSError:
        pass  # No os.devnull: exit anyway, the reader is gone.
    sys.exit(0)
