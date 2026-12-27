#!/usr/bin/env python3
"""Build the shared fixture of docs/spec/output-file-contract.toml.

Writes, under ``tests/fixtures/output_file/``:

* ``output_file_cases.json``: the cases. Each case is a condition (what the
  output path is before the run, which flags name it, what fd 1 is) and what
  every CLI must do (exit status, the one error line, the bytes and the mode
  left at each path). The expectations are the contract's rules written out;
  none is copied from a runtime's output.
* ``run-error.onnx`` and ``run-error.onnx.json``: a graph with the signature
  of ``tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx`` that loads,
  and whose every run fails inside ONNX Runtime (a Gather with an index far
  out of range, applied to data that depends on the input, so no constant
  folding at load can reach it). The config is that model's config. A
  phoneme id out of the vocabulary is not used for this: a runtime may
  refuse it before ONNX Runtime runs.

Modes:

    uv run --no-sync python scripts/build_output_file_fixtures.py
        write the files.
    uv run --no-sync python scripts/build_output_file_fixtures.py --check
        exit 1 when a committed file differs from what this script writes.
    uv run --no-sync python scripts/build_output_file_fixtures.py --probe-canonical
        run the training-side canonical (``piper_train.infer_onnx``, which
        writes ``<--output-dir>/output.wav``) on the cases marked
        ``canonical`` and print where it departs from the contract. It
        changes no file of the repository.

The probe is also the reference reading of the case schema (``SCHEMA``
below): ``run_case`` sets a case up in a temporary directory, runs a command
and checks every expectation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "output_file"
CASES_PATH = OUT_DIR / "output_file_cases.json"
RUN_ERROR_MODEL = OUT_DIR / "run-error.onnx"
RUN_ERROR_CONFIG = OUT_DIR / "run-error.onnx.json"
BASE_MODEL = "tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx"
BASE_CONFIG = BASE_MODEL + ".json"
CONTRACT = "docs/spec/output-file-contract.toml"

# The one error line (contract [error_line]).
SUBSYSTEMS = ("output-file", "output-dir", "output-timing", "inference")
CODES = {
    "output-file": (
        "parent-missing",
        "is-directory",
        "not-a-directory",
        "permission-denied",
        "open-failed",
        "write-failed",
    ),
    "output-timing": (
        "parent-missing",
        "is-directory",
        "not-a-directory",
        "permission-denied",
        "open-failed",
        "write-failed",
    ),
    "output-dir": (
        "is-directory",
        "not-a-directory",
        "permission-denied",
        "open-failed",
        "write-failed",
    ),
    "inference": ("run-failed",),
}
ERROR_LINE_REGEX = (
    r"^piper-plus: (output-file|output-dir|output-timing|inference): "
    r"([a-z]+(?:-[a-z]+)*) \((.*)\)$"
)
# Lines no CLI prints on stderr, in any case (contract [error_line] and
# [ort_log]): stack traces of Python / C# / Rust / Go, and ONNX Runtime's own
# log lines (its default logger, and the Rust ort crate's tracing target).
FORBIDDEN_STDERR = (
    r"Traceback \(most recent call last\)",
    r"^\s*File \".*\", line \d+",
    r"Unhandled exception",
    r"^\s+at [\w.`<>\[\]]+\(.*\)",
    r"panicked at",
    r"^goroutine \d+ \[",
    r"\[[EWIV]:onnxruntime:",
    r"\bort::[a-z_]+",
)

# Stripped from every stderr line before the patterns are matched: the Rust
# tracing output is coloured even when stderr is not a terminal.
ANSI_ESCAPE_REGEX = r"\x1b\[[0-9;]*[A-Za-z]"

STD_DEVICE_PATHS = {
    "posix": {
        "stdout": ["-", "/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"],
        "stderr": ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"],
    },
    "windows": {"stdout": ["-"], "stderr": []},
}

# How a path is classified (contract [std_device]): by its exact string, on
# the platform the CLI runs on; anything else is a regular path and opened.
PATH_CLASSIFICATION = [
    {"path": "-", "posix": "stdout", "windows": "stdout"},
    {"path": "/dev/stdout", "posix": "stdout", "windows": "regular"},
    {"path": "/dev/fd/1", "posix": "stdout", "windows": "regular"},
    {"path": "/proc/self/fd/1", "posix": "stdout", "windows": "regular"},
    {"path": "/dev/stderr", "posix": "stderr", "windows": "regular"},
    {"path": "/dev/fd/2", "posix": "stderr", "windows": "regular"},
    {"path": "/proc/self/fd/2", "posix": "stderr", "windows": "regular"},
    {"path": "/dev/fd/3", "posix": "regular", "windows": "regular"},
    {"path": "/dev/null", "posix": "regular", "windows": "regular"},
    {"path": "/dev/stdout/", "posix": "regular", "windows": "regular"},
    {"path": "/DEV/STDOUT", "posix": "regular", "windows": "regular"},
    {"path": "--", "posix": "regular", "windows": "regular"},
    {"path": "./-", "posix": "regular", "windows": "regular"},
    {"path": "output.wav", "posix": "regular", "windows": "regular"},
    {"path": "CON", "posix": "regular", "windows": "regular"},
]

SCHEMA = {
    "paths": (
        "Every relative path is relative to a fresh temporary directory (the "
        "case root), which is also the CLI's working directory. An absolute "
        "path (a std device) is used as written; on Windows a path starting "
        "with / is on the drive of the case root."
    ),
    "platforms": "posix = Linux and macOS; windows. A runtime skips a case whose platforms do not include its own.",
    "skip_as_root": "true: skip when the test runs as uid 0 (permission bits do not stop root).",
    "requires": (
        "CLI flags the case uses. A CLI without one of them skips the case "
        "(contract [cli.runtimes.*].flags)."
    ),
    "canonical": (
        "true: the case also applies to the training-side canonical "
        "(piper_train.infer_onnx), run with --output-dir <case root> in place "
        "of --output-file output.wav; it writes <case root>/output.wav, and its "
        "error lines name the output-dir subsystem where the case says output-file."
    ),
    "model": "ok = tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx; run-error = tests/fixtures/output_file/run-error.onnx (configs next to them).",
    "umask": "octal string: run the CLI with this umask (POSIX).",
    "input": (
        "default = the CLI's usual input (input.text with input.language; the npm CLI, "
        "which has no text mode, input.jsonl with --json-input); jsonl = input.jsonl on "
        "stdin with --json-input in every CLI (requires json-input)."
    ),
    "setup": {
        "file": "create a regular file: content = UTF-8 text, size = that many 'x' bytes after it (optional), mode = octal string (optional, set after writing)",
        "dir": "create a directory (and its parents); mode = octal string (optional, set last)",
        "symlink": "create a symbolic link at path pointing to target (as written, relative to the link's directory)",
        "hardlink": "create a hard link at path to the existing file target",
        "fifo": "create a named pipe at path; the test reads it on a thread from before the CLI starts until EOF and checks what it read",
    },
    "args": "flag name -> value. output-file / output-timing / output-dir; the test spells each flag as its CLI does (-f, --output_file ...).",
    "ansi_escape_regex": "removed from each stderr line before error_line.regex and forbidden_stderr are matched",
    "stdout": {
        "pipe": "fd 1 is a pipe the test reads (default)",
        "file": "fd 1 is a regular file opened write-only, already holding prefix and positioned at its end",
        "append": "fd 1 is a regular file opened with O_APPEND, already holding prefix",
        "socket": "fd 1 is one end of a Unix socketpair; the test reads the other end",
        "closed": (
            "fd 1 is a pipe whose read end the test closed before starting the CLI, "
            "so every write fails with EPIPE (start the child with the default SIGPIPE "
            "disposition, as Python's subprocess does with restore_signals=True)"
        ),
    },
    "expect": {
        "exit_code": "the CLI's exit status",
        "error": (
            "null: no stderr line matches error_line.regex. Otherwise exactly one "
            "stderr line matches it, with this subsystem and code; its parentheses "
            "hold the path as given (output-file / output-timing / output-dir), "
            "optionally followed by ': <detail>', or the reason (inference)."
        ),
        "stdout": (
            "wav = exactly one complete WAV and nothing else; prefix-then-wav = the "
            "prefix bytes, then exactly one complete WAV and nothing else; timing = "
            "non-empty, not a WAV; empty; any = not checked"
        ),
        "stderr_contains_wav": "true: stderr holds one complete WAV as a contiguous run of bytes",
        "files": {
            "wav": "a complete WAV (RIFF/WAVE, RIFF size + 8 = file size, PCM 16-bit mono at the config's sample rate, data chunk not empty)",
            "unchanged": "the bytes setup wrote, unchanged",
            "absent": "nothing at the path (lstat fails)",
            "timing": "a non-empty regular file that is not a WAV",
            "directory": "still a directory",
            "dir-with-one-wav": "a directory holding exactly one file, a complete WAV",
            "fifo-wav": "what the test read from the named pipe is one complete WAV",
            "mode": "octal string: st_mode & 0o777 (checked on POSIX only)",
            "symlink_to": "the path is still a symbolic link with this target",
            "same_file_as": "same device and inode as this other path (a hard link kept)",
        },
    },
}


def _f(path: str, expect: str, **extra) -> dict:
    return {"path": path, "expect": expect, **extra}


def _err(subsystem: str, code: str) -> dict:
    return {"subsystem": subsystem, "code": code}


OLD_WAV = "OLD CONTENT"
OLD_TIMING = "OLD TIMING"
# Longer than any WAV of the input, so an overwrite that does not truncate
# leaves bytes after the new RIFF chunk.
OLD_SIZE = 262144

CASES: list[dict] = [
    # ------------------------------------------------------- regular path
    {
        "id": "new-file",
        "rule": "regular_path",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": True,
        "umask": "022",
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("output.wav", "wav", mode="0644")],
        },
    },
    {
        "id": "new-file-umask-077",
        "rule": "regular_path.new_file_mode",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": True,
        "umask": "077",
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("output.wav", "wav", mode="0600")],
        },
    },
    {
        "id": "existing-file-truncated-mode-kept",
        "rule": "regular_path.existing",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": True,
        "setup": [
            {
                "op": "file",
                "path": "output.wav",
                "content": OLD_WAV,
                "size": OLD_SIZE,
                "mode": "0600",
            }
        ],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("output.wav", "wav", mode="0600")],
        },
    },
    {
        "id": "symlink-target-written",
        "rule": "regular_path.symlink",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": True,
        "setup": [
            {
                "op": "file",
                "path": "target.wav",
                "content": OLD_WAV,
                "size": OLD_SIZE,
                "mode": "0600",
            },
            {"op": "symlink", "path": "output.wav", "target": "target.wav"},
        ],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [
                {"path": "output.wav", "expect": "wav", "symlink_to": "target.wav"},
                _f("target.wav", "wav", mode="0600"),
            ],
        },
    },
    {
        "id": "hardlink-kept",
        "rule": "regular_path.existing",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": True,
        "setup": [
            {"op": "file", "path": "output.wav", "content": OLD_WAV, "mode": "0644"},
            {"op": "hardlink", "path": "alias.wav", "target": "output.wav"},
        ],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [
                _f("output.wav", "wav", same_file_as="alias.wav"),
                _f("alias.wav", "wav"),
            ],
        },
    },
    {
        "id": "fifo-written-in-order",
        "rule": "regular_path.sequential",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "setup": [{"op": "fifo", "path": "output.wav"}],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("output.wav", "fifo-wav")],
        },
    },
    # ------------------------------------------------ open failures
    {
        "id": "parent-missing",
        "rule": "missing_parent",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "missing/output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "parent-missing"),
            "files": [_f("missing", "absent")],
        },
    },
    {
        "id": "path-is-directory",
        "rule": "open_failure",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": True,
        "setup": [{"op": "dir", "path": "output.wav"}],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "is-directory"),
            "files": [_f("output.wav", "directory")],
        },
    },
    {
        "id": "parent-is-file",
        "rule": "open_failure",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": False,
        "setup": [{"op": "file", "path": "taken", "content": OLD_WAV}],
        "args": {"output-file": "taken/output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "not-a-directory"),
            "files": [_f("taken", "unchanged")],
        },
    },
    {
        "id": "parent-not-writable",
        "rule": "open_failure",
        "platforms": ["posix"],
        "skip_as_root": True,
        "requires": ["output-file"],
        "canonical": False,
        "setup": [{"op": "dir", "path": "ro", "mode": "0555"}],
        "args": {"output-file": "ro/output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "permission-denied"),
            "files": [_f("ro/output.wav", "absent")],
        },
    },
    {
        "id": "existing-file-not-writable",
        "rule": "open_failure",
        "platforms": ["posix"],
        "skip_as_root": True,
        "requires": ["output-file"],
        "canonical": True,
        "setup": [
            {"op": "file", "path": "output.wav", "content": OLD_WAV, "mode": "0444"}
        ],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "permission-denied"),
            "files": [_f("output.wav", "unchanged", mode="0444")],
        },
    },
    # ------------------------------------------- synthesis failure
    {
        "id": "run-error-no-file",
        "rule": "synthesis_failure",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": True,
        "model": "run-error",
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("inference", "run-failed"),
            "files": [_f("output.wav", "absent")],
        },
    },
    {
        "id": "run-error-existing-file-untouched",
        "rule": "synthesis_failure",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": True,
        "model": "run-error",
        "setup": [
            {"op": "file", "path": "output.wav", "content": OLD_WAV, "mode": "0600"}
        ],
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 1,
            "error": _err("inference", "run-failed"),
            "files": [_f("output.wav", "unchanged", mode="0600")],
        },
    },
    {
        "id": "run-error-timing-untouched",
        "rule": "synthesis_failure",
        "platforms": ["posix", "windows"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "model": "run-error",
        "setup": [{"op": "file", "path": "timing.json", "content": OLD_TIMING}],
        "args": {"output-file": "output.wav", "output-timing": "timing.json"},
        "expect": {
            "exit_code": 1,
            "error": _err("inference", "run-failed"),
            "files": [_f("output.wav", "absent"), _f("timing.json", "unchanged")],
        },
    },
    # ----------------------------------------------------- timing
    {
        "id": "timing-after-wav",
        "rule": "timing",
        "platforms": ["posix", "windows"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "args": {"output-file": "output.wav", "output-timing": "timing.json"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("output.wav", "wav"), _f("timing.json", "timing")],
        },
    },
    {
        "id": "wav-fails-no-timing",
        "rule": "timing",
        "platforms": ["posix", "windows"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "args": {"output-file": "missing/output.wav", "output-timing": "timing.json"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "parent-missing"),
            "files": [_f("missing", "absent"), _f("timing.json", "absent")],
        },
    },
    {
        "id": "wav-fails-timing-untouched",
        "rule": "timing",
        "platforms": ["posix", "windows"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "setup": [
            {"op": "dir", "path": "output.wav"},
            {"op": "file", "path": "timing.json", "content": OLD_TIMING},
        ],
        "args": {"output-file": "output.wav", "output-timing": "timing.json"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "is-directory"),
            "files": [_f("output.wav", "directory"), _f("timing.json", "unchanged")],
        },
    },
    {
        "id": "timing-fails-wav-kept",
        "rule": "timing",
        "platforms": ["posix", "windows"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "args": {"output-file": "output.wav", "output-timing": "missing/timing.json"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-timing", "parent-missing"),
            "files": [_f("output.wav", "wav"), _f("missing", "absent")],
        },
    },
    {
        "id": "timing-symlink-target-written",
        "rule": "timing",
        "platforms": ["posix"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "setup": [
            {
                "op": "file",
                "path": "target.json",
                "content": OLD_TIMING,
                "mode": "0600",
            },
            {"op": "symlink", "path": "timing.json", "target": "target.json"},
        ],
        "args": {"output-file": "output.wav", "output-timing": "timing.json"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [
                _f("output.wav", "wav"),
                {
                    "path": "timing.json",
                    "expect": "timing",
                    "symlink_to": "target.json",
                },
                _f("target.json", "timing", mode="0600"),
            ],
        },
    },
    # ------------------------------------------------- output-dir
    {
        "id": "output-dir-created",
        "rule": "output_dir",
        "platforms": ["posix", "windows"],
        "requires": ["output-dir"],
        "canonical": False,
        "args": {"output-dir": "new/sub"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("new/sub", "dir-with-one-wav")],
        },
    },
    {
        "id": "output-dir-is-file",
        "rule": "output_dir",
        "platforms": ["posix", "windows"],
        "requires": ["output-dir"],
        "canonical": False,
        "setup": [{"op": "file", "path": "taken", "content": OLD_WAV}],
        "args": {"output-dir": "taken"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-dir", "not-a-directory"),
            "files": [_f("taken", "unchanged")],
        },
    },
    # ------------------------------------------------------- JSONL
    {
        "id": "jsonl-output-file",
        "rule": "jsonl",
        "platforms": ["posix", "windows"],
        "requires": ["output-file", "json-input"],
        "canonical": False,
        "input": "jsonl",
        "args": {"output-file": "output.wav"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "files": [_f("output.wav", "wav"), _f("line_001.wav", "absent")],
        },
    },
    # -------------------------------------------------- std devices
    {
        "id": "dash-stdout-pipe",
        "rule": "std_device",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "-"},
        "expect": {"exit_code": 0, "error": None, "stdout": "wav"},
    },
    {
        "id": "dash-stdout-append",
        "rule": "std_device",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": False,
        "stdout": {"kind": "append", "prefix": "HEADER\n"},
        "args": {"output-file": "-"},
        "expect": {"exit_code": 0, "error": None, "stdout": "prefix-then-wav"},
    },
    {
        "id": "dev-stdout-pipe",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "/dev/stdout"},
        "expect": {"exit_code": 0, "error": None, "stdout": "wav"},
    },
    {
        "id": "dev-stdout-file",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "stdout": {"kind": "file", "prefix": "HEADER\n"},
        "args": {"output-file": "/dev/stdout"},
        "expect": {"exit_code": 0, "error": None, "stdout": "prefix-then-wav"},
    },
    {
        "id": "dev-stdout-append",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "stdout": {"kind": "append", "prefix": "HEADER\n"},
        "args": {"output-file": "/dev/stdout"},
        "expect": {"exit_code": 0, "error": None, "stdout": "prefix-then-wav"},
    },
    {
        "id": "dev-stdout-socket",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "stdout": {"kind": "socket"},
        "args": {"output-file": "/dev/stdout"},
        "expect": {"exit_code": 0, "error": None, "stdout": "wav"},
    },
    {
        "id": "dev-fd-1-pipe",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "/dev/fd/1"},
        "expect": {"exit_code": 0, "error": None, "stdout": "wav"},
    },
    {
        "id": "proc-self-fd-1-pipe",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "/proc/self/fd/1"},
        "expect": {"exit_code": 0, "error": None, "stdout": "wav"},
    },
    {
        "id": "dev-stderr",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "/dev/stderr"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "stdout": "empty",
            "stderr_contains_wav": True,
        },
    },
    {
        "id": "timing-to-dev-stdout",
        "rule": "std_device",
        "platforms": ["posix"],
        "requires": ["output-file", "output-timing"],
        "canonical": False,
        "args": {"output-file": "output.wav", "output-timing": "/dev/stdout"},
        "expect": {
            "exit_code": 0,
            "error": None,
            "stdout": "timing",
            "files": [_f("output.wav", "wav")],
        },
    },
    {
        "id": "dash-stdout-closed-early",
        "rule": "std_device.broken_pipe",
        "platforms": ["posix", "windows"],
        "requires": ["output-file"],
        "canonical": False,
        "stdout": {"kind": "closed"},
        "args": {"output-file": "-"},
        "expect": {"exit_code": 0, "error": None, "stdout": "any"},
    },
    {
        "id": "dev-stdout-closed-early",
        "rule": "std_device.broken_pipe",
        "platforms": ["posix"],
        "requires": ["output-file"],
        "canonical": False,
        "stdout": {"kind": "closed"},
        "args": {"output-file": "/dev/stdout"},
        "expect": {"exit_code": 0, "error": None, "stdout": "any"},
    },
    {
        "id": "windows-dev-stdout-is-a-path",
        "rule": "std_device.windows",
        "platforms": ["windows"],
        "requires": ["output-file"],
        "canonical": False,
        "args": {"output-file": "/dev/stdout"},
        "expect": {
            "exit_code": 1,
            "error": _err("output-file", "parent-missing"),
            "stdout": "empty",
            "files": [_f("/dev", "absent")],
        },
    },
]


def build_cases() -> dict:
    cases = []
    for case in CASES:
        full = {
            "id": case["id"],
            "rule": case["rule"],
            "platforms": case["platforms"],
            "skip_as_root": case.get("skip_as_root", False),
            "requires": case["requires"],
            "canonical": case["canonical"],
            "model": case.get("model", "ok"),
            "input": case.get("input", "default"),
            "umask": case.get("umask"),
            "setup": case.get("setup", []),
            "args": case["args"],
            "stdout": case.get("stdout", {"kind": "pipe"}),
            "expect": {
                "exit_code": case["expect"]["exit_code"],
                "error": case["expect"]["error"],
                "stdout": case["expect"].get("stdout", "any"),
                "stderr_contains_wav": case["expect"].get("stderr_contains_wav", False),
                "files": case["expect"].get("files", []),
            },
        }
        cases.append(full)
    return {
        "schema_version": 1,
        "generated_by": "scripts/build_output_file_fixtures.py",
        "contract": CONTRACT,
        "models": {
            "ok": {"model": BASE_MODEL, "config": BASE_CONFIG},
            "run-error": {
                "model": RUN_ERROR_MODEL.relative_to(REPO_ROOT).as_posix(),
                "config": RUN_ERROR_CONFIG.relative_to(REPO_ROOT).as_posix(),
            },
        },
        "input": {
            "text": "abc",
            "language": "en",
            "jsonl": '{"phoneme_ids": [1, 0, 4, 0, 5, 0, 6, 0, 2]}',
            "note": (
                "A CLI with a text mode runs --text/positional text with --language; "
                "one without (the npm CLI) writes the jsonl line to stdin with --json-input. "
                "Copy the model and its config into the case root or another temporary "
                "directory first (the ORT optimized-model cache is written next to the model)."
            ),
        },
        "env": {"PIPER_PLUS_DISABLE_WARMUP": "1", "PIPER_PLUS_DISABLE_CACHE": "1"},
        "error_line": {
            "regex": ERROR_LINE_REGEX,
            "subsystems": list(SUBSYSTEMS),
            "codes": {k: list(v) for k, v in CODES.items()},
            "exit_code": 1,
        },
        "forbidden_stderr": list(FORBIDDEN_STDERR),
        "ansi_escape_regex": ANSI_ESCAPE_REGEX,
        "std_device_paths": STD_DEVICE_PATHS,
        "path_classification": PATH_CLASSIFICATION,
        "schema": SCHEMA,
        "cases": cases,
    }


# ---------------------------------------------------------- run-error model


def build_run_error_model() -> bytes:
    import onnx
    from onnx import TensorProto as T, helper as h

    inputs = [
        h.make_tensor_value_info("input", T.INT64, ["batch_size", "phonemes"]),
        h.make_tensor_value_info("input_lengths", T.INT64, ["batch_size"]),
        h.make_tensor_value_info("scales", T.FLOAT, [3]),
        h.make_tensor_value_info("lid", T.INT64, ["batch_size"]),
        h.make_tensor_value_info(
            "prosody_features", T.INT64, ["batch_size", "phonemes", 3]
        ),
    ]
    outputs = [
        h.make_tensor_value_info("output", T.FLOAT, ["batch_size", 1, "time"]),
        h.make_tensor_value_info("durations", T.FLOAT, ["batch_size", "phonemes"]),
    ]
    initializers = [
        h.make_tensor("far_index", T.INT64, [1], [1 << 40]),
        h.make_tensor("axis_1", T.INT64, [1], [1]),
        h.make_tensor("zero", T.FLOAT, [], [0.0]),
    ]
    nodes = [
        # Every input reaches an output, so none is pruned at load.
        h.make_node("Cast", ["input"], ["ids_f"], name="ids_f", to=T.FLOAT),
        h.make_node("Cast", ["input_lengths"], ["len_f"], name="len_f", to=T.FLOAT),
        h.make_node("ReduceSum", ["len_f"], ["len_s"], name="len_s", keepdims=0),
        h.make_node("ReduceSum", ["scales"], ["scales_s"], name="scales_s", keepdims=0),
        h.make_node("Cast", ["lid"], ["lid_f"], name="lid_f", to=T.FLOAT),
        h.make_node("ReduceSum", ["lid_f"], ["lid_s"], name="lid_s", keepdims=0),
        h.make_node(
            "Cast", ["prosody_features"], ["pros_f"], name="pros_f", to=T.FLOAT
        ),
        h.make_node("ReduceSum", ["pros_f"], ["pros_s"], name="pros_s", keepdims=0),
        h.make_node(
            "Sum", ["len_s", "scales_s", "lid_s", "pros_s"], ["all_s"], name="all_s"
        ),
        h.make_node("Mul", ["all_s", "zero"], ["nothing"], name="nothing"),
        h.make_node("Add", ["ids_f", "nothing"], ["durations"], name="durations"),
        h.make_node(
            "Unsqueeze", ["durations", "axis_1"], ["audio_src"], name="audio_src"
        ),
        # The run error: index 2**40 on an axis as long as the input.
        h.make_node(
            "Gather",
            ["audio_src", "far_index"],
            ["output"],
            name="run_error_gather",
            axis=2,
        ),
    ]
    graph = h.make_graph(nodes, "run_error", inputs, outputs, initializers)
    model = h.make_model(
        graph,
        opset_imports=[h.make_opsetid("", 15)],
        ir_version=8,
        producer_name="piper-plus scripts/build_output_file_fixtures.py",
        producer_version="1",
    )
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def verify_run_error_model(data: bytes) -> str | None:
    """None when the model loads and its run fails in ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 4
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    feed = {
        "input": np.array([[1, 0, 4, 0, 5, 0, 6, 0, 2]], dtype=np.int64),
        "input_lengths": np.array([9], dtype=np.int64),
        "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
        "lid": np.array([1], dtype=np.int64),
        "prosody_features": np.zeros((1, 9, 3), dtype=np.int64),
    }
    try:
        session.run(None, feed)
    except Exception as exc:  # noqa: BLE001 - any ORT failure is the point
        if "Gather" not in str(exc):
            return f"the run failed, but not in the Gather node: {exc}"
        return None
    return "the run did not fail"


def expected_files() -> dict[Path, bytes]:
    model = build_run_error_model()
    error = verify_run_error_model(model)
    if error:
        raise SystemExit(f"run-error.onnx: {error}")
    config = (REPO_ROOT / BASE_CONFIG).read_bytes()
    cases = (json.dumps(build_cases(), indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    return {CASES_PATH: cases, RUN_ERROR_MODEL: model, RUN_ERROR_CONFIG: config}


# ------------------------------------------------------------- reference run


def _wav_problem(data: bytes, sample_rate: int) -> str | None:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return f"not a WAV ({len(data)} bytes, starts {data[:12]!r})"
    riff = int.from_bytes(data[4:8], "little") + 8
    if riff != len(data):
        return f"RIFF size + 8 = {riff}, {len(data)} bytes"
    pos = 12
    fmt = None
    data_len = None
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data_len = size
        pos += 8 + size + (size & 1)
    if fmt is None or data_len is None:
        return "no fmt or data chunk"
    tag = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if (tag, channels, rate, bits) != (1, 1, sample_rate, 16):
        return f"fmt {tag=} {channels=} {rate=} {bits=}"
    if data_len == 0:
        return "empty data chunk"
    return None


def _find_wav(data: bytes, sample_rate: int) -> bool:
    start = data.find(b"RIFF")
    while start >= 0:
        riff = int.from_bytes(data[start + 4 : start + 8], "little") + 8
        if _wav_problem(data[start : start + riff], sample_rate) is None:
            return True
        start = data.find(b"RIFF", start + 1)
    return False


def _setup(root: Path, steps: list[dict]) -> dict[str, bytes]:
    written: dict[str, bytes] = {}
    for step in steps:
        path = root / step["path"]
        op = step["op"]
        if op == "file":
            data = step.get("content", "").encode("utf-8") + b"x" * step.get("size", 0)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            written[step["path"]] = data
        elif op == "dir":
            path.mkdir(parents=True, exist_ok=True)
        elif op == "symlink":
            os.symlink(step["target"], path)
        elif op == "hardlink":
            os.link(root / step["target"], path)
        elif op == "fifo":
            os.mkfifo(path)
        else:
            raise ValueError(f"unknown setup op {op}")
        if "mode" in step:
            os.chmod(path, int(step["mode"], 8))
    return written


def run_case(
    case: dict, command: list[str], root: Path, env: dict, sample_rate: int
) -> list[str]:
    """Set up ``case`` in ``root``, run ``command`` there, return the problems."""
    written = _setup(root, case["setup"])
    fifo_data: dict[str, bytes] = {}
    readers = []
    for step in case["setup"]:
        if step["op"] == "fifo":

            def read(p=root / step["path"], key=step["path"]):
                with open(p, "rb") as fifo:
                    fifo_data[key] = fifo.read()

            thread = threading.Thread(target=read, daemon=True)
            thread.start()
            readers.append(thread)
    umask = int(case["umask"], 8) if case["umask"] else None
    kind = case["stdout"]["kind"]
    if kind not in ("pipe",):
        raise NotImplementedError(
            f"the reference run reads stdout as a pipe only, not {kind}"
        )
    proc = subprocess.run(
        command,
        cwd=root,
        env=env,
        capture_output=True,
        umask=umask if umask is not None else -1,
        timeout=600,
        check=False,
    )
    for thread in readers:
        thread.join(timeout=10)
    problems: list[str] = []
    expect = case["expect"]
    if proc.returncode != expect["exit_code"]:
        problems.append(f"exit {proc.returncode}, expected {expect['exit_code']}")
    stderr = proc.stderr.decode("utf-8", "replace")
    lines = [re.sub(ANSI_ESCAPE_REGEX, "", line) for line in stderr.splitlines()]
    for pattern in FORBIDDEN_STDERR:
        hit = next((line for line in lines if re.search(pattern, line)), None)
        if hit is not None:
            problems.append(f"stderr has a forbidden line: {hit[:160]!r}")
    matches = [m for m in (re.match(ERROR_LINE_REGEX, line) for line in lines) if m]
    if expect["error"] is None:
        if matches:
            problems.append(f"unexpected error line: {matches[0].group(0)!r}")
    elif len(matches) != 1:
        tail = " | ".join(lines[-3:])[:300]
        problems.append(
            f"{len(matches)} error lines, expected 1 ({expect['error']}); stderr ends: {tail!r}"
        )
    elif (matches[0].group(1), matches[0].group(2)) != (
        expect["error"]["subsystem"],
        expect["error"]["code"],
    ):
        problems.append(
            f"error line {matches[0].group(0)!r}, expected {expect['error']}"
        )
    out = expect["stdout"]
    if out == "wav":
        problem = _wav_problem(proc.stdout, sample_rate)
        if problem:
            problems.append(f"stdout: {problem}")
    elif out == "empty" and proc.stdout:
        problems.append(f"stdout has {len(proc.stdout)} bytes, expected none")
    elif out == "timing" and (not proc.stdout or b"RIFF" in proc.stdout):
        problems.append("stdout is not a timing document")
    if expect["stderr_contains_wav"] and not _find_wav(proc.stderr, sample_rate):
        problems.append("stderr holds no complete WAV")
    for item in expect["files"]:
        rel = item["path"]
        path = root / rel
        what = item["expect"]
        exists = os.path.lexists(path)
        if what == "absent":
            if exists:
                problems.append(f"{rel}: exists, expected absent")
            continue
        if what == "fifo-wav":
            problem = _wav_problem(fifo_data.get(rel, b""), sample_rate)
            if problem:
                problems.append(f"{rel} (fifo): {problem}")
            continue
        if not exists:
            problems.append(f"{rel}: absent, expected {what}")
            continue
        if what == "wav":
            problem = _wav_problem(path.read_bytes(), sample_rate)
            if problem:
                problems.append(f"{rel}: {problem}")
        elif what == "unchanged":
            if path.read_bytes() != written[rel]:
                problems.append(f"{rel}: changed")
        elif what == "timing":
            data = path.read_bytes()
            if not data or data.startswith(b"RIFF"):
                problems.append(f"{rel}: not a timing file")
        elif what == "directory":
            if not path.is_dir():
                problems.append(f"{rel}: not a directory")
        elif what == "dir-with-one-wav":
            entries = list(path.iterdir()) if path.is_dir() else []
            if len(entries) != 1 or _wav_problem(entries[0].read_bytes(), sample_rate):
                problems.append(f"{rel}: {len(entries)} entries, expected one WAV")
        if "mode" in item and os.name != "nt":
            mode = stat.S_IMODE(os.stat(path).st_mode)
            if mode != int(item["mode"], 8):
                problems.append(f"{rel}: mode {mode:04o}, expected {item['mode']}")
        if "symlink_to" in item:
            if not path.is_symlink():
                problems.append(f"{rel}: not a symlink any more")
            elif os.readlink(path) != item["symlink_to"]:
                problems.append(f"{rel}: points to {os.readlink(path)}")
        if "same_file_as" in item:
            a, b = os.stat(path), os.stat(root / item["same_file_as"])
            if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
                problems.append(
                    f"{rel}: not the same file as {item['same_file_as']} (hard link broken)"
                )
    return problems


def probe_canonical() -> int:
    fixture = build_cases()
    platform = "windows" if os.name == "nt" else "posix"
    env = dict(os.environ, **fixture["env"])
    departures = 0
    for case in fixture["cases"]:
        if not case["canonical"] or platform not in case["platforms"]:
            continue
        if case["skip_as_root"] and hasattr(os, "geteuid") and os.geteuid() == 0:
            continue
        spec = fixture["models"][case["model"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            root.mkdir()
            models = Path(tmp) / "models"
            models.mkdir()
            model = models / "model.onnx"
            config = models / "model.onnx.json"
            if case["model"] == "run-error":
                model.write_bytes(build_run_error_model())
            else:
                shutil.copyfile(REPO_ROOT / spec["model"], model)
            shutil.copyfile(REPO_ROOT / spec["config"], config)
            sample_rate = json.loads(config.read_text(encoding="utf-8"))["audio"][
                "sample_rate"
            ]
            command = [
                sys.executable,
                "-m",
                "piper_train.infer_onnx",
                "--model",
                str(model),
                "--config",
                str(config),
                "--output-dir",
                str(root),
                "--text",
                fixture["input"]["text"],
                "--language",
                fixture["input"]["language"],
            ]
            child_env = dict(env, PYTHONPATH=str(REPO_ROOT / "src" / "python"))
            case = json.loads(json.dumps(case))
            error = case["expect"]["error"]
            if error and error["subsystem"] == "output-file":
                error["subsystem"] = "output-dir"
            problems = run_case(case, command, root, child_env, sample_rate)
            # The case root is the output dir; chmod back so cleanup works.
            for dirpath, dirnames, _ in os.walk(root):
                for name in dirnames:
                    os.chmod(Path(dirpath) / name, 0o755)
        status = "ok" if not problems else "DEPARTS"
        departures += bool(problems)
        print(f"{status:8} {case['id']}")
        for problem in problems:
            print(f"         - {problem}")
    print(f"canonical: {departures} case(s) depart from the contract")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="fail when a committed file is stale"
    )
    mode.add_argument(
        "--probe-canonical",
        action="store_true",
        help="run piper_train.infer_onnx on the canonical cases",
    )
    args = parser.parse_args(argv)
    if args.probe_canonical:
        return probe_canonical()
    files = expected_files()
    if args.check:
        stale = [
            p for p, data in files.items() if not p.is_file() or p.read_bytes() != data
        ]
        for path in stale:
            print(
                f"{path.relative_to(REPO_ROOT)} is stale; run: "
                "uv run --no-sync python scripts/build_output_file_fixtures.py"
            )
        return 1 if stale else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        path.write_bytes(data)
        print(f"wrote {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
