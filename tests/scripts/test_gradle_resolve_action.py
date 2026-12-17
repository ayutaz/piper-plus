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


MIRROR_SCRIPT = ACTION.parent / "maven-central-mirror.gradle"
MIRROR_URL = "https://maven-central.storage-download.googleapis.com/maven2/"


def _steps() -> list[dict]:
    return yaml.safe_load(ACTION.read_text(encoding="utf-8"))["runs"]["steps"]


def _step(prefix: str) -> dict:
    matches = [step for step in _steps() if step["name"].startswith(prefix)]
    assert len(matches) == 1, f"expected one step named {prefix!r}"
    return matches[0]


def _script(use_installed: bool) -> str:
    script = _step("Resolve Gradle dependencies")["run"]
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


# -- Maven Central mirror (HTTP 429 on GitHub runners) -----------------------


def test_mirror_is_installed_before_the_first_resolve():
    names = [step["name"] for step in _steps()]
    mirror = names.index(_step("Route Maven Central")["name"])
    resolve = names.index(_step("Resolve Gradle dependencies")["name"])
    # The init script must exist before Gradle first starts in the job;
    # every later Gradle step reads it from the same GRADLE_USER_HOME.
    assert mirror < resolve


def test_mirror_step_copies_the_init_script_into_gradle_user_home(tmp_path: Path):
    action_dir = tmp_path / "action"
    action_dir.mkdir()
    shutil.copy(MIRROR_SCRIPT, action_dir / MIRROR_SCRIPT.name)
    gradle_home = tmp_path / "gradle-home"
    env = {
        **os.environ,
        "GITHUB_ACTION_PATH": action_dir.as_posix(),
        "GRADLE_USER_HOME": gradle_home.as_posix(),
    }
    result = subprocess.run(
        [_bash_executable(), "-euo", "pipefail", "-c", _step("Route Maven Central")["run"]],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    installed = gradle_home / "init.d" / MIRROR_SCRIPT.name
    assert installed.read_bytes() == MIRROR_SCRIPT.read_bytes()


def test_mirror_script_prepends_the_mirror_to_both_repository_lists():
    text = MIRROR_SCRIPT.read_text(encoding="utf-8")
    assert f"'{MIRROR_URL}'" in text
    # beforeSettings runs before settings.gradle.kts adds google(),
    # mavenCentral() and gradlePluginPortal(), so the mirror is tried first;
    # Gradle stops at a 429 instead of falling through to the next one.
    assert "beforeSettings" in text
    assert "settings.pluginManagement.repositories" in text
    assert "settings.dependencyResolutionManagement.repositories" in text
    # Project-level repositories would break FAIL_ON_PROJECT_REPOS.
    assert "allprojects" not in text
    assert "project.repositories" not in text


def test_mirror_script_keeps_the_implicit_plugin_portal():
    text = MIRROR_SCRIPT.read_text(encoding="utf-8")
    assert "settingsEvaluated" in text
    assert "gradlePluginPortal()" in text


def test_android_settings_still_list_the_original_repositories():
    """The mirror is CI-only; local builds keep resolving as before."""
    for settings in (
        REPO_ROOT / "android" / "settings.gradle.kts",
        REPO_ROOT / "examples" / "android-g2p-sample" / "settings.gradle.kts",
    ):
        text = settings.read_text(encoding="utf-8")
        assert "storage-download.googleapis.com" not in text
        for repo in ("google()", "mavenCentral()", "gradlePluginPortal()"):
            assert repo in text, f"{settings}: {repo} missing"


def _mirror_excluded_group_patterns() -> list[str]:
    import re

    text = (ACTION.parent / "maven-central-mirror.gradle").read_text(encoding="utf-8")
    patterns = re.findall(r"excludeGroupByRegex\s+'([^']+)'", text)
    assert patterns, "the mirror no longer declares any excluded group"
    # Groovy single-quoted strings keep backslashes doubled.
    return [p.replace("\\\\", "\\") for p in patterns]


def test_mirror_serves_maven_central_groups_under_com_google_android():
    """com.google.android:annotations lives on Maven Central, not google().

    Excluding it from the mirror sends the request straight to
    repo.maven.apache.org, which answers runners with HTTP 429 (CodeQL kotlin,
    2026-12-17).
    """
    import re

    patterns = _mirror_excluded_group_patterns()
    for group in ["com.google.android", "com.google.guava", "org.jetbrains.kotlin"]:
        hits = [p for p in patterns if re.fullmatch(p, group)]
        assert not hits, f"{group} is on Maven Central but the mirror skips it: {hits}"


def test_mirror_still_skips_groups_only_google_hosts():
    import re

    patterns = _mirror_excluded_group_patterns()
    for group in ["androidx.core", "com.android.tools.build", "com.google.android.material"]:
        assert any(re.fullmatch(p, group) for p in patterns), group
