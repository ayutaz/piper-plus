"""One pinned Android NDK for every workflow and Gradle module.

``.github/actions/android-ndk`` points ANDROID_NDK_HOME at one exact NDK
version. The ubuntu-24.04 image ships that version preinstalled, so the step
downloads nothing; if a newer image drops it, the action installs that same
version with sdkmanager and never another one. Before this, every Android
job ran android-actions/setup-android (~10 s) and ``sdkmanager "ndk;26.1"``
(~13-30 s), and every Gradle job also downloaded AGP's default NDK
(27.0.12077973, ~22 s) for the ``:piper-plus`` module, which had no
``ndkVersion``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
ACTION = ROOT / ".github" / "actions" / "android-ndk" / "action.yml"
USES = "./.github/actions/android-ndk"
GRADLE_DIRS = ("android", "examples/android-g2p-sample")

# Workflows whose android-ndk jobs never run on a pull request, so a change to
# the action cannot be tested there through the pull request paths.
NO_PR_PATH = {
    # build-android runs on tags and workflow_dispatch only.
    "release-shared-lib.yml",
}

# Jobs that run Gradle on android/ but build no native code. AGP still looks
# for ndkVersion at configuration; it finds the preinstalled pin (or installs
# that same version itself, the image's licenses being accepted).
GRADLE_WITHOUT_NATIVE = {
    # Runs compileReleaseKotlin only, for the CodeQL extractor.
    ("codeql.yml", "analyze"),
}


def _bash() -> str:
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash, "Bash is required for this test"
        return bash
    for variable in ("ProgramW6432", "PROGRAMFILES", "ProgramFiles"):
        root = os.environ.get(variable)
        if root and (Path(root) / "Git" / "bin" / "bash.exe").is_file():
            return str(Path(root) / "Git" / "bin" / "bash.exe")
    git = shutil.which("git.exe") or shutil.which("git")
    if git:
        candidate = Path(git).resolve().parent.parent / "bin" / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    pytest.skip("Git for Windows Bash is required; refusing the WSL bash launcher")


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _workflows() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def _trigger(doc: dict) -> dict:
    trigger = doc.get(True, doc.get("on"))
    return trigger if isinstance(trigger, dict) else {}


def _resolve(value: str, doc: dict, job: dict) -> str:
    match = re.fullmatch(r"\$\{\{\s*env\.(\w+)\s*\}\}", value.strip())
    if not match:
        return value
    name = match.group(1)
    env = {**(doc.get("env") or {}), **(job.get("env") or {})}
    assert name in env, f"env.{name} is not set at workflow or job level"
    return str(env[name])


def _ndk_steps():
    for path in _workflows():
        doc = _load(path)
        for job_id, job in (doc.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if step.get("uses") == USES:
                    version = (step.get("with") or {}).get("version", "")
                    yield path.name, job_id, _resolve(str(version), doc, job)


def _gradle_pins() -> dict[str, str]:
    pins = {}
    for gradle in sorted((ROOT / "android").glob("*/build.gradle.kts")):
        text = gradle.read_text(encoding="utf-8")
        if "externalNativeBuild" not in text:
            continue
        match = re.search(r'^\s*ndkVersion\s*=\s*"([^"]+)"', text, re.MULTILINE)
        rel = gradle.relative_to(ROOT).as_posix()
        assert match, f"{rel} builds native code but does not pin ndkVersion"
        pins[rel] = match.group(1)
    return pins


def test_one_ndk_version_everywhere():
    seen = {f"{wf}:{job}": version for wf, job, version in _ndk_steps()}
    seen.update(_gradle_pins())
    assert len(seen) >= 10, seen
    versions = set(seen.values())
    assert len(versions) == 1, f"NDK pins drifted apart: {seen}"
    (version,) = versions
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), version


def _job_text(job: dict) -> str:
    return yaml.safe_dump(job.get("steps") or [], sort_keys=False)


def _runs_android_gradle(job: dict) -> bool:
    for step in job.get("steps") or []:
        workdir = str(
            step.get("working-directory")
            or (step.get("with") or {}).get("working-directory")
            or ""
        )
        command = str(step.get("run") or "")
        if workdir in GRADLE_DIRS and re.search(r"\bgradlew?\b", command):
            return True
    return False


def test_every_android_build_uses_the_pinned_action():
    checked = 0
    for path in _workflows():
        doc = _load(path)
        for job_id, job in (doc.get("jobs") or {}).items():
            text = _job_text(job)
            assert "nttld/setup-ndk" not in text, f"{path.name}:{job_id}"
            assert not re.search(r"sdkmanager[^\n]*ndk;", text), (
                f"{path.name}:{job_id} installs the NDK itself; use {USES}"
            )
            if "android.toolchain.cmake" not in text and not _runs_android_gradle(job):
                continue
            if (path.name, job_id) in GRADLE_WITHOUT_NATIVE:
                continue
            checked += 1
            names = [step.get("uses") for step in job.get("steps") or []]
            assert USES in names, f"{path.name}:{job_id} builds for Android without {USES}"
    # build-native x2, kotlin Gradle jobs x4, publish, bundle-size x2, release-shared-lib.
    assert checked >= 9, checked


def test_pull_requests_rerun_when_the_action_changes():
    for name in sorted({wf for wf, _job, _version in _ndk_steps()}):
        if name in NO_PR_PATH:
            continue
        pull_request = _trigger(_load(WORKFLOWS / name)).get("pull_request") or {}
        paths = pull_request.get("paths")
        if paths is None:
            continue
        assert ".github/actions/android-ndk/**" in paths, name


def test_action_writes_no_cache():
    text = ACTION.read_text(encoding="utf-8")
    assert "actions/cache" not in text
    assert "setup-android" not in text


def test_kotlin_ci_packages_the_jnilibs_zip_without_rebuilding():
    """android-build.yml built build-native's three .so files a second time."""
    assert not (WORKFLOWS / "android-build.yml").exists()
    doc = _load(WORKFLOWS / "kotlin-g2p-ci.yml")
    job = doc["jobs"]["package-android"]
    # `changes` skips it when only :piper-plus (the TTS module) changed.
    assert job["needs"] == ["changes", "build-native"]
    assert job["if"] == (
        "github.event_name != 'pull_request' && needs.changes.outputs.g2p == 'true'"
    )
    assert "cmake" not in _job_text(job)
    push_paths = _trigger(doc)["push"]["paths"]
    for path in (
        "src/cpp/**",
        "CMakeLists.txt",
        "cmake/**",
        "scripts/install_onnxruntime_nuget.sh",
        "scripts/download_ort_android.sh",
        ".github/actions/ort-cache/**",
        ".github/actions/android-ndk/**",
    ):
        assert path in push_paths, path


# -- the action's script -------------------------------------------------------


def _script() -> str:
    steps = _load(ACTION)["runs"]["steps"]
    assert len(steps) == 1
    return steps[0]["run"]


def _fake_sdkmanager(sdk: Path, *, version: str | None, fail: bool = False) -> Path:
    tool = sdk / "cmdline-tools" / "latest" / "bin" / "sdkmanager"
    tool.parent.mkdir(parents=True)
    log = sdk / "sdkmanager.log"
    body = ['#!/usr/bin/env bash', f'echo "$*" >> "{log.as_posix()}"']
    if fail:
        body.append("exit 1")
    elif version is not None:
        ndk = sdk / "ndk" / version
        body += [
            f'mkdir -p "{ndk.as_posix()}"',
            f'printf "Pkg.Desc = Android NDK\\nPkg.Revision = {version}\\n" '
            f'> "{ndk.as_posix()}/source.properties"',
        ]
    tool.write_text("\n".join(body) + "\n", encoding="utf-8")
    tool.chmod(0o755)
    return log


def _run(tmp_path: Path, version: str, sdk: Path):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir(exist_ok=True)
    sleep = fakebin / "sleep"
    sleep.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    sleep.chmod(0o755)
    env_file = tmp_path / "github_env"
    out_file = tmp_path / "github_output"
    env_file.write_text("", encoding="utf-8")
    out_file.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{fakebin}{os.pathsep}{os.environ.get('PATH', '')}",
        "NDK_VERSION": version,
        "ANDROID_HOME": sdk.as_posix(),
        "GITHUB_ENV": env_file.as_posix(),
        "GITHUB_OUTPUT": out_file.as_posix(),
    }
    result = subprocess.run(
        [_bash(), "-c", _script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, env_file.read_text(encoding="utf-8"), out_file.read_text(encoding="utf-8")


def _preinstall(sdk: Path, version: str) -> None:
    ndk = sdk / "ndk" / version
    ndk.mkdir(parents=True)
    (ndk / "source.properties").write_text(
        f"Pkg.Desc = Android NDK\nPkg.Revision = {version}\nPkg.BaseRevision = {version}\n",
        encoding="utf-8",
    )


def test_preinstalled_ndk_is_used_without_sdkmanager(tmp_path):
    sdk = tmp_path / "sdk"
    _preinstall(sdk, "27.3.13750724")
    log = _fake_sdkmanager(sdk, version=None, fail=True)
    result, env, out = _run(tmp_path, "27.3.13750724", sdk)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not log.exists()
    ndk = (sdk / "ndk" / "27.3.13750724").as_posix()
    for name in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_NDK"):
        assert f"{name}={ndk}\n" in env
    assert out == f"ndk-path={ndk}\n"


def test_missing_ndk_installs_exactly_that_version(tmp_path):
    sdk = tmp_path / "sdk"
    # Another NDK in the same directory name must not count as installed.
    _preinstall(sdk, "27.3.1375072")
    (sdk / "ndk" / "27.3.1375072").rename(sdk / "ndk" / "27.3.13750724")
    log = _fake_sdkmanager(sdk, version="27.3.13750724")
    result, env, _out = _run(tmp_path, "27.3.13750724", sdk)
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text(encoding="utf-8") == "--install ndk;27.3.13750724\n"
    assert "::notice::" in result.stdout
    assert "ANDROID_NDK_HOME=" in env


def test_failing_sdkmanager_fails_the_step(tmp_path):
    sdk = tmp_path / "sdk"
    log = _fake_sdkmanager(sdk, version=None, fail=True)
    result, env, _out = _run(tmp_path, "27.3.13750724", sdk)
    assert result.returncode == 1
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3
    assert "::error::" in result.stdout
    assert env == ""


@pytest.mark.parametrize("version", ["r27d", "27.3", "27.3.13750724; rm -rf /", ""])
def test_rejects_a_version_that_is_not_exact(tmp_path, version):
    sdk = tmp_path / "sdk"
    log = _fake_sdkmanager(sdk, version="27.3.13750724")
    result, env, _out = _run(tmp_path, version, sdk)
    assert result.returncode == 1
    assert not log.exists()
    assert env == ""
