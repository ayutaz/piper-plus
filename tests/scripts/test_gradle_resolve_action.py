"""Regression tests for the bounded Gradle dependency resolver action."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
ACTION = REPO_ROOT / ".github" / "actions" / "gradle-resolve" / "action.yml"


def _bash_executable() -> str:
    """Return Git for Windows Bash, never the WSL launcher."""
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash and Path(bash).is_file(), "Bash is required for this test"
        return bash

    candidates: list[Path] = []
    for variable in ("ProgramW6432", "PROGRAMFILES", "ProgramFiles"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "Git" / "bin" / "bash.exe")
    git = shutil.which("git.exe") or shutil.which("git")
    if git:
        candidates.append(Path(git).resolve().parent.parent / "bin" / "bash.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise AssertionError(
        "Git for Windows Bash is required; refusing the WSL bash launcher"
    )


def _script(use_installed: bool) -> str:
    action = yaml.safe_load(ACTION.read_text(encoding="utf-8"))
    script = action["runs"]["steps"][0]["run"]
    return script.replace(
        "${{ inputs.use-installed-gradle }}", "true" if use_installed else "false"
    )


def _executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run(
    tmp_path: Path, *, use_installed: bool, exit_code: int
) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gradle_name = "gradle" if use_installed else "gradlew"
    _executable(
        (bin_dir / gradle_name) if use_installed else (tmp_path / gradle_name),
        f'#!/bin/sh\nprintf "%s %s\\n" "$0" "$*" >> "calls.log"\nexit {exit_code}\n',
    )
    _executable(
        bin_dir / "sleep",
        '#!/bin/sh\nprintf "sleep %s\\n" "$*" >> "calls.log"\n',
    )
    # Keep the runner PATH inherited while the temp bin shadows only
    # Gradle/sleep. The shell-side export uses Git Bash's POSIX spelling on
    # Windows, so a System32 WSL shim cannot intercept this test.
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
    }
    # Export through Git Bash itself. This preserves the inherited runner PATH
    # and avoids passing a Windows path that Git Bash would parse incorrectly.
    script = 'export PATH="$PWD/bin:$PATH"\n' + _script(use_installed)
    return subprocess.run(
        [_bash_executable(), "-euo", "pipefail", "-c", script],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_bash_selection_uses_real_executable():
    bash = _bash_executable()
    assert Path(bash).is_file()
    if os.name == "nt":
        assert Path(bash).name.lower() == "bash.exe"
        assert Path(bash).parent.name.lower() == "bin"


def test_wrapper_is_default_and_succeeds_without_installed_gradle(tmp_path: Path):
    result = _run(tmp_path, use_installed=False, exit_code=0)

    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert "gradlew :help" in calls
    assert "--refresh-dependencies" not in calls
    assert "sdkmanager" not in _script(False)


def test_sample_mode_uses_path_gradle_without_wrapper(tmp_path: Path):
    result = _run(tmp_path, use_installed=True, exit_code=0)

    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert "gradle :help" in calls
    assert not (tmp_path / "gradlew").exists()


def test_failed_executable_retries_three_times_then_fails(tmp_path: Path):
    result = _run(tmp_path, use_installed=False, exit_code=1)

    assert result.returncode == 1
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    attempts = [line for line in calls if "gradlew :help" in line]
    assert len(attempts) == 3
    # Gradle caches a 404 as a missing module; only retries bypass that
    # cache, so the first attempt stays a normal (cache-friendly) resolve.
    assert "--refresh-dependencies" not in attempts[0]
    assert all(line.endswith(" --refresh-dependencies") for line in attempts[1:])
    assert sum(line == "sleep 15" for line in calls) == 2
    assert "failed after 3 attempts" in result.stderr


def test_installed_gradle_retries_also_refresh_dependencies(tmp_path: Path):
    result = _run(tmp_path, use_installed=True, exit_code=1)

    assert result.returncode == 1
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    attempts = [line for line in calls if "gradle :help" in line]
    assert len(attempts) == 3
    assert "--refresh-dependencies" not in attempts[0]
    assert all(line.endswith(" --refresh-dependencies") for line in attempts[1:])
