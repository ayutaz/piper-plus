"""The runtime entry points started from a deleted working directory.

There ``getcwd`` fails (``FileNotFoundError``), so a ``Path.cwd()`` evaluated
while the argument parser is built turns ``--help`` and ``--version`` into a
traceback. The CLI and the HTTP server read the working directory only when
they resolve a model from ``--data-dir`` (#784 / #735).

The child is started through ``/bin/sh``, which enters a fresh directory,
removes it and then execs ``python -m ...``; the test process keeps its own
working directory. Windows refuses to remove a process's working directory,
so the case cannot happen there.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import piper_plus


# The directory that holds the piper_plus package under test.
_PACKAGE_PARENT = str(Path(piper_plus.__file__).resolve().parent.parent)

# $1 is the directory to enter and remove; the rest is the command.
_ENTER_REMOVE_AND_EXEC = 'cd "$1" && rmdir "$1" && shift && exec "$@"'


def _hide_torch(root: Path) -> Path:
    """A directory whose ``torch`` package fails to import.

    ``piper_plus.voice`` imports ``piper_train.ort_utils``, and
    ``piper_train/__init__.py`` loads ``torch`` when it is installed (its
    ``_compat`` shims for checkpoints). An installed ``piper-plus`` has no
    torch and skips that on ``ImportError``; the CI jobs install the training
    extras too, and on Linux torch's oneMKL then aborts in a deleted working
    directory ("Cannot load libtorch_cpu.so"), which is torch's limit, not the
    CLI's. The child gets this directory first on its import path so it runs
    as an installed ``piper-plus`` does.
    """
    stub = root / "no_torch" / "torch"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text(
        'raise ImportError("torch is hidden: the CLI runs as an installed piper-plus")\n',
        encoding="utf-8",
    )
    return stub.parent


def _run_from_removed_directory(
    directory: Path, hidden: Path, *command: str
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    # Some CI jobs import piper_plus from the working directory instead of an
    # installed package; that directory is gone here, so put the package's
    # parent (as an absolute path) on the child's import path, after the
    # directory that hides torch.
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(hidden), _PACKAGE_PARENT, env.get("PYTHONPATH", "")) if p
    )
    return subprocess.run(  # noqa: S603 — /bin/sh, sys.executable and args are trusted
        ["/bin/sh", "-c", _ENTER_REMOVE_AND_EXEC, "sh", str(directory), *command],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=env,
    )


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows cannot remove a process's working directory.",
)
@pytest.mark.parametrize(
    ("module", "flag", "expected"),
    [
        ("piper_plus", "--help", "--data-dir"),
        ("piper_plus", "--version", None),
        ("piper_plus.http_server", "--help", "--data-dir"),
    ],
)
def test_entry_point_flag_works_from_a_deleted_working_directory(
    tmp_path: Path, module: str, flag: str, expected: str | None
):
    doomed = tmp_path / "doomed"
    doomed.mkdir()

    result = _run_from_removed_directory(
        doomed, _hide_torch(tmp_path), sys.executable, "-m", module, flag
    )

    assert not doomed.exists(), "the shell did not remove the working directory"
    assert result.returncode == 0, (
        f"python -m {module} {flag} failed from a deleted working directory:\n"
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "Traceback" not in result.stderr
    if expected is None:
        assert result.stdout.strip()
    else:
        assert expected in result.stdout


def test_data_dir_still_searches_the_working_directory_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """``--data-dir`` adds to the working directory; it does not replace it."""
    from piper_plus import __main__ as cli

    seen: dict[str, object] = {}

    def fake_find_voice(name, data_dirs):
        seen["data_dirs"] = list(data_dirs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "get_voices", lambda *_a, **_k: {})
    monkeypatch.setattr(cli, "ensure_voice_exists", lambda *_a, **_k: None)
    monkeypatch.setattr(cli, "find_voice", fake_find_voice)
    monkeypatch.chdir(tmp_path)
    extra = tmp_path / "extra"
    monkeypatch.setattr(
        sys,
        "argv",
        ["piper-plus", "-m", "no-such-voice", "--data-dir", str(extra), "hello"],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert seen["data_dirs"] == [str(Path.cwd()), str(extra)]
