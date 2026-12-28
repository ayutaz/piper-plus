"""A closed stdout reader on Windows (EINVAL) ends the CLI like EPIPE does.

Windows reports a write to a pipe whose reader closed as OSError EINVAL, not
BrokenPipeError; the CLIs end a BrokenPipeError quietly with exit 0
(docs/spec/output-file-contract.toml [std_device] broken_pipe), so the
docker CLI printed a traceback and exited 120 on windows-latest
(dash-stdout-closed-early). The OS is not Windows here, so the Windows check
(output_file._is_windows, not the shared os.name: replacing it broke pathlib
on Python 3.11) and the write are replaced.
"""

from __future__ import annotations

import errno

import pytest

from piper_train import output_file


pytestmark = pytest.mark.unit


def _raise(error: OSError):
    def write(fd: int, data: bytes) -> None:
        raise error

    return write


def test_einval_on_windows_is_a_closed_pipe(monkeypatch):
    monkeypatch.setattr(output_file, "_is_windows", lambda: True)
    monkeypatch.setattr(
        output_file,
        "_write_std_bytes",
        _raise(OSError(errno.EINVAL, "Invalid argument")),
    )

    with pytest.raises(BrokenPipeError):
        output_file.write_output("-", b"RIFF", "output-file")


def test_einval_elsewhere_is_not_a_closed_pipe(monkeypatch):
    monkeypatch.setattr(output_file, "_is_windows", lambda: False)
    monkeypatch.setattr(
        output_file,
        "_write_std_bytes",
        _raise(OSError(errno.EINVAL, "Invalid argument")),
    )

    with pytest.raises(OSError) as info:
        output_file.write_output("-", b"RIFF", "output-file")
    assert not isinstance(info.value, BrokenPipeError)


def test_epipe_stays_a_closed_pipe(monkeypatch):
    monkeypatch.setattr(
        output_file, "_write_std_bytes", _raise(BrokenPipeError(errno.EPIPE, "x"))
    )

    with pytest.raises(BrokenPipeError):
        output_file.write_output("-", b"RIFF", "output-file")
