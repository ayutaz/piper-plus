"""Regression tests for the bounded Gradle dependency resolver action."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
ACTION = REPO_ROOT / ".github" / "actions" / "gradle-resolve" / "action.yml"


def _script(use_installed: bool) -> str:
    action = yaml.safe_load(ACTION.read_text(encoding="utf-8"))
    script = action["runs"]["steps"][0]["run"]
    return script.replace(
        "${{ inputs.use-installed-gradle }}", "true" if use_installed else "false"
    )


def _executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run(tmp_path: Path, *, use_installed: bool, exit_code: int) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    gradle_name = "gradle" if use_installed else "gradlew"
    _executable(
        (bin_dir / gradle_name) if use_installed else (tmp_path / gradle_name),
        "#!/bin/sh\n"
        f'printf "%s %s\\n" "$0" "$*" >> "{log}"\n'
        f"exit {exit_code}\n",
    )
    _executable(
        bin_dir / "sleep",
        f'printf "sleep %s\\n" "$*" >> "{log}"\n',
    )
    # Keep the real shell utilities available while the temp bin shadows only
    # Gradle/sleep; this mirrors a runner PATH without allowing host Gradle.
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(bin_dir), "/usr/bin", "/bin")),
        "HOME": str(tmp_path / "home"),
    }
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _script(use_installed)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_wrapper_is_default_and_succeeds_without_installed_gradle(tmp_path: Path):
    result = _run(tmp_path, use_installed=False, exit_code=0)

    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert "gradlew :help" in calls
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
    assert sum("gradlew :help" in line for line in calls) == 3
    assert sum(line == "sleep 15" for line in calls) == 2
    assert "failed after 3 attempts" in result.stderr
