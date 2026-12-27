"""Runs the cases of tests/fixtures/output_file/output_file_cases.json.

The reading of the case schema (``schema`` in the fixture) shared by the
Python CLIs' consumer tests of ``docs/spec/output-file-contract.toml``:

* ``src/python/tests/test_infer_onnx_output_file.py`` (piper_train.infer_onnx)
* ``src/python_run/tests/test_cli_output_file.py`` (python -m piper_plus)
* ``docker/python-inference/test_cli_output_file.py`` (inference.py --output)

Each test names the fixture and passes it to :func:`load`. Every
expectation is read from the fixture; nothing is copied from a CLI's
output. The CLI is started with :mod:`subprocess` (its real entry point), in
a fresh case root that is also its working directory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import stat
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
# Set by load(): each consumer test names the fixture and loads it.
FIXTURE: dict = {}
PLATFORM = "windows" if os.name == "nt" else "posix"


def load(path: Path) -> dict:
    """Read the fixture at *path* (the consumer test names it) and keep it."""
    FIXTURE.clear()
    FIXTURE.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return FIXTURE


def cases_for(flags: set[str], *, canonical: bool = False) -> list[dict]:
    """The cases a CLI with *flags* runs (contract [cli.runtimes.*].flags)."""
    selected = []
    for case in FIXTURE["cases"]:
        if canonical and not case["canonical"]:
            continue
        if not canonical and not set(case["requires"]) <= flags:
            continue
        selected.append(case)
    return selected


def skip_reason(case: dict) -> str | None:
    """Why *case* cannot run here (platform, uid 0), else None."""
    if PLATFORM not in case["platforms"]:
        return f"case {case['id']} is for {case['platforms']}, not {PLATFORM}"
    if case["skip_as_root"] and hasattr(os, "geteuid") and os.geteuid() == 0:
        return f"case {case['id']} needs a non-root user (permission bits)"
    return None


# ----------------------------------------------------------------- WAV checks


def wav_problem(data: bytes, sample_rate: int) -> str | None:
    """None for one complete WAV (fixture schema expect.files.wav)."""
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
        if cid == b"fmt ":
            fmt = data[pos + 8 : pos + 8 + size]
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


def contains_wav(data: bytes, sample_rate: int) -> bool:
    start = data.find(b"RIFF")
    while start >= 0:
        riff = int.from_bytes(data[start + 4 : start + 8], "little") + 8
        if wav_problem(data[start : start + riff], sample_rate) is None:
            return True
        start = data.find(b"RIFF", start + 1)
    return False


# ---------------------------------------------------------------------- setup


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


def copy_model(
    case: dict, dest: Path, name: str = "model.onnx"
) -> tuple[Path, Path, int]:
    """Copy the case's model and config into *dest* as *name*; return them
    and the sample rate."""
    spec = FIXTURE["models"][case["model"]]
    dest.mkdir(parents=True, exist_ok=True)
    model = dest / name
    config = dest / f"{name}.json"
    shutil.copyfile(REPO_ROOT / spec["model"], model)
    shutil.copyfile(REPO_ROOT / spec["config"], config)
    sample_rate = json.loads(config.read_text(encoding="utf-8"))["audio"]["sample_rate"]
    return model, config, sample_rate


# ------------------------------------------------------------------------ run


def run_case(
    case: dict,
    tmp_path: Path,
    build_command: Callable[[dict, Path, Path, Path], tuple[list[str], bytes | None]],
    *,
    env: dict[str, str] | None = None,
    output_dir_subsystem: bool = False,
    model_name: str = "model.onnx",
    stderr_only: str | None = None,
) -> list[str]:
    """Set *case* up under *tmp_path*, run the CLI, return the problems.

    *build_command(case, root, model, config)* returns the argv and the bytes
    for stdin (None for no stdin). *output_dir_subsystem*: the canonical's
    reading, where an error the case names output-file is an output-dir one.
    *model_name*: the file name the model is copied as (``tsukuyomi.onnx``
    turns the model usage notice on). *stderr_only*: ``"wav"``: stderr must
    be exactly one complete WAV; ``"timing"``: exactly one JSON timing
    document; nothing else on it either way (contract [std_device]
    nothing_else_on_that_stream, beyond the fixture's contiguous-run check).
    """
    root = tmp_path / "root"
    root.mkdir()
    model, config, sample_rate = copy_model(case, tmp_path / "models", model_name)
    written = _setup(root, case["setup"])

    fifo_data: dict[str, bytes] = {}
    readers: list[threading.Thread] = []
    for step in case["setup"]:
        if step["op"] == "fifo":

            def read_fifo(p=root / step["path"], key=step["path"]):
                with open(p, "rb") as fifo:
                    fifo_data[key] = fifo.read()

            thread = threading.Thread(target=read_fifo, daemon=True)
            thread.start()
            readers.append(thread)

    command, stdin_data = build_command(case, root, model, config)
    child_env = _with_coverage_config(
        dict(os.environ if env is None else env, **FIXTURE["env"])
    )
    umask = int(case["umask"], 8) if case["umask"] else -1

    kind = case["stdout"]["kind"]
    prefix = case["stdout"].get("prefix", "").encode("utf-8")
    stdout_file: Path | None = None
    stdout_fd: int | None = None
    sock_reader: socket.socket | None = None
    sock_data = bytearray()
    sock_thread: threading.Thread | None = None
    if kind == "pipe":
        stdout_arg: int = subprocess.PIPE
    elif kind in ("file", "append"):
        stdout_file = tmp_path / "stdout.bin"
        stdout_file.write_bytes(prefix)
        flags = os.O_WRONLY | (os.O_APPEND if kind == "append" else 0)
        stdout_fd = os.open(stdout_file, flags)
        os.lseek(stdout_fd, 0, os.SEEK_END)
        stdout_arg = stdout_fd
    elif kind == "socket":
        sock_reader, sock_writer = socket.socketpair()
        stdout_fd = os.dup(sock_writer.fileno())
        sock_writer.close()
        stdout_arg = stdout_fd

        def read_sock() -> None:
            while chunk := sock_reader.recv(65536):
                sock_data.extend(chunk)

        sock_thread = threading.Thread(target=read_sock, daemon=True)
        sock_thread.start()
    elif kind == "closed":
        read_end, stdout_fd = os.pipe()
        os.close(read_end)
        stdout_arg = stdout_fd
    else:
        raise ValueError(f"unknown stdout kind {kind}")

    try:
        proc = subprocess.run(
            command,
            cwd=root,
            env=child_env,
            input=stdin_data,
            stdin=None if stdin_data is not None else subprocess.DEVNULL,
            stdout=stdout_arg,
            stderr=subprocess.PIPE,
            umask=umask,
            timeout=600,
            check=False,
        )
    finally:
        if stdout_fd is not None:
            os.close(stdout_fd)
    for thread in readers:
        thread.join(timeout=10)
    if sock_thread is not None:
        sock_thread.join(timeout=10)
        sock_reader.close()

    if kind == "pipe":
        stdout = proc.stdout
    elif stdout_file is not None:
        stdout = stdout_file.read_bytes()
    elif kind == "socket":
        stdout = bytes(sock_data)
    else:
        stdout = b""

    problems: list[str] = []
    expect = case["expect"]
    if proc.returncode != expect["exit_code"]:
        problems.append(f"exit {proc.returncode}, expected {expect['exit_code']}")

    stderr = proc.stderr.decode("utf-8", "replace")
    lines = [
        re.sub(FIXTURE["ansi_escape_regex"], "", line) for line in stderr.splitlines()
    ]
    for pattern in FIXTURE["forbidden_stderr"]:
        hit = next((line for line in lines if re.search(pattern, line)), None)
        if hit is not None:
            problems.append(f"stderr has a forbidden line: {hit[:200]!r}")
    regex = FIXTURE["error_line"]["regex"]
    matches = [m for m in (re.match(regex, line) for line in lines) if m]
    error = expect["error"]
    if (
        error is not None
        and output_dir_subsystem
        and error["subsystem"] == "output-file"
    ):
        error = dict(error, subsystem="output-dir")
    if error is None:
        if matches:
            problems.append(f"unexpected error line: {matches[0].group(0)!r}")
    elif len(matches) != 1:
        tail = " | ".join(lines[-4:])[:400]
        problems.append(
            f"{len(matches)} error lines, expected 1 ({error}); stderr ends: {tail!r}"
        )
    else:
        line = matches[0]
        if (line.group(1), line.group(2)) != (error["subsystem"], error["code"]):
            problems.append(f"error line {line.group(0)!r}, expected {error}")
        elif error["subsystem"] != "inference":
            given = _given_path(case, error["subsystem"], root, output_dir_subsystem)
            inside = line.group(3)
            # The path as given, optionally ": <detail>". The output-dir
            # subsystem covers the directory and the files in it, so a line
            # may name a file under the given directory.
            prefixes = [given + ": "]
            if error["subsystem"] == "output-dir":
                prefixes += [given + "/", given + os.sep]
            if inside != given and not inside.startswith(tuple(prefixes)):
                problems.append(
                    f"error line {line.group(0)!r} does not name the path as given ({given!r})"
                )

    out = expect["stdout"]
    if out == "wav":
        problem = wav_problem(stdout, sample_rate)
        if problem:
            problems.append(f"stdout: {problem}")
    elif out == "prefix-then-wav":
        if not stdout.startswith(prefix):
            problems.append(f"stdout lost its prefix: starts {stdout[:16]!r}")
        else:
            problem = wav_problem(stdout[len(prefix) :], sample_rate)
            if problem:
                problems.append(f"stdout after the prefix: {problem}")
    elif out == "empty":
        if stdout:
            problems.append(f"stdout has {len(stdout)} bytes, expected none")
    elif out == "timing":
        if not stdout or b"RIFF" in stdout:
            problems.append(f"stdout is not a timing document: {stdout[:60]!r}")
    if expect["stderr_contains_wav"] and not contains_wav(proc.stderr, sample_rate):
        problems.append("stderr holds no complete WAV")
    if stderr_only == "wav":
        problem = wav_problem(proc.stderr, sample_rate)
        if problem:
            text = proc.stderr.decode("utf-8", "replace")[:300]
            problems.append(f"stderr is not only one WAV: {problem}; starts {text!r}")
    elif stderr_only == "timing":
        try:
            json.loads(proc.stderr.decode("utf-8"))
        except ValueError as e:
            text = proc.stderr.decode("utf-8", "replace")[:300]
            problems.append(
                f"stderr is not only one timing document: {e}; starts {text!r}"
            )

    for item in expect["files"]:
        problems.extend(_check_file(item, root, written, fifo_data, sample_rate))

    # Leave the case root removable (read-only directories of the setup).
    for dirpath, dirnames, _ in os.walk(root):
        for name in dirnames:
            try:
                os.chmod(Path(dirpath) / name, 0o755)
            except OSError:
                pass
    return problems


def _given_path(case: dict, subsystem: str, root: Path, output_dir: bool) -> str:
    if output_dir:
        # The canonical runs with --output-dir <case root> and writes
        # <root>/output.wav: its line names that directory or the file in it.
        return str(root)
    return case["args"][subsystem]


def _check_file(
    item: dict,
    root: Path,
    written: dict[str, bytes],
    fifo_data: dict[str, bytes],
    sample_rate: int,
) -> list[str]:
    rel = item["path"]
    path = root / rel
    what = item["expect"]
    exists = os.path.lexists(path)
    problems: list[str] = []
    if what == "absent":
        if exists:
            problems.append(f"{rel}: exists, expected absent")
        return problems
    if what == "fifo-wav":
        problem = wav_problem(fifo_data.get(rel, b""), sample_rate)
        if problem:
            problems.append(f"{rel} (fifo): {problem}")
        return problems
    if not exists:
        return [f"{rel}: absent, expected {what}"]
    if what == "wav":
        problem = wav_problem(path.read_bytes(), sample_rate)
        if problem:
            problems.append(f"{rel}: {problem}")
    elif what == "unchanged":
        if path.read_bytes() != written[rel]:
            problems.append(f"{rel}: changed")
    elif what == "timing":
        data = path.read_bytes()
        if not data or data.startswith(b"RIFF") or not path.is_file():
            problems.append(f"{rel}: not a timing file")
    elif what == "directory":
        if not path.is_dir():
            problems.append(f"{rel}: not a directory")
    elif what == "dir-with-one-wav":
        entries = list(path.iterdir()) if path.is_dir() else []
        if len(entries) != 1 or wav_problem(entries[0].read_bytes(), sample_rate):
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


def _with_coverage_config(env: dict[str, str]) -> dict[str, str]:
    """Point a measured child at the coverage config the parent read.

    The child runs in the case root, so pytest-cov's "find the config in the
    working directory" (COV_CORE_CONFIG = os.pathsep) finds none there and
    the child records statement data next to the parent's branch data,
    which coverage then refuses to combine.
    """
    if env.get("COV_CORE_CONFIG") != os.pathsep:
        return env
    try:
        import coverage  # noqa: PLC0415
    except ImportError:
        return env
    current = coverage.Coverage.current()
    config_file = getattr(getattr(current, "config", None), "config_file", None)
    if config_file:
        env["COV_CORE_CONFIG"] = os.path.abspath(config_file)
    return env


def python_env(*paths: Path) -> dict[str, str]:
    """os.environ with *paths* put first on PYTHONPATH."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    joined = os.pathsep.join(str(p) for p in paths)
    env["PYTHONPATH"] = joined + (os.pathsep + existing if existing else "")
    return env


__all__ = [
    "FIXTURE",
    "PLATFORM",
    "REPO_ROOT",
    "cases_for",
    "load",
    "python_env",
    "run_case",
    "skip_reason",
]
