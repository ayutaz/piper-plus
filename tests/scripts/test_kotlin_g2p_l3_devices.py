"""The Android L3 instrumented tests run on minSdk 24, targetSdk 34 and API 35.

``android/piper-plus-g2p`` declares ``minSdk = 24``, but L3 ran on one
Gradle Managed Device (Pixel 6, API 34) only, so JNI loading on the old
bionic of API 24-33 was never exercised (#1107). L3 is now a matrix over API
levels:

- API 34 (targetSdk) runs on every pull request, as before.
- API 24 (minSdk) also runs on a pull request that changes android/, the C
  API the JNI glue calls or the workflow (the ``changes`` job): a JNI
  signature only the API 24 runtime rejects (#1393) passed API 34.
- API 24 and API 35 (compileSdk) run on a push to dev and on
  workflow_dispatch (docs/ci/pr-vs-dev-matrix.md).
- Gradle Managed Devices refuse API 26 and lower (AGP 8.7.3,
  ``ManagedDeviceInstrumentationTestTask``: "API level 26 and lower is
  currently not supported for Gradle Managed devices"), so the minSdk entry
  runs ``connectedDebugAndroidTest`` on reactivecircus/android-emulator-runner,
  pinned by commit SHA.
- Gradle reports success when no test ran, so every device's own results
  must hold at least one test case.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "kotlin-g2p-ci.yml"
GRADLE = ROOT / "android" / "piper-plus-g2p" / "build.gradle.kts"
BASELINE = ROOT / "scripts" / "action_sha_baseline.json"
JOB = "instrumented-tests"
EMULATOR_RUNNER = "reactivecircus/android-emulator-runner"
# AGP refuses Gradle Managed Devices at this API level and below.
GMD_MAX_REFUSED_API = 26

_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)


def _doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text("utf-8"))


def _job() -> dict:
    return _doc()["jobs"][JOB]


def _gradle_int(name: str) -> int:
    match = re.search(rf"^\s*{name}\s*=\s*(\d+)", GRADLE.read_text("utf-8"), re.MULTILINE)
    assert match, f"{name} not found in {GRADLE}"
    return int(match.group(1))


def _managed_devices() -> dict[str, int]:
    text = GRADLE.read_text("utf-8")
    found = re.findall(
        r'create<com\.android\.build\.api\.dsl\.ManagedVirtualDevice>\("(\w+)"\)\s*\{(.*?)\}',
        text,
        re.DOTALL,
    )
    devices = {}
    for name, body in found:
        level = re.search(r"apiLevel\s*=\s*(\d+)", body)
        assert level, f"{name} has no apiLevel"
        devices[name] = int(level.group(1))
    return devices


def _apis(event: str, minsdk: str = "true") -> list[int]:
    """API levels of the matrix; ``minsdk`` is the ``changes`` job's output."""
    matrix = _job()["strategy"]["matrix"]
    ctx = ci_job_matrix._context(event, {})
    ctx["needs"] = {"changes": {"outputs": {"minsdk": minsdk}, "result": "success"}}
    combos = ci_job_matrix.expand_matrix(matrix, ctx)
    return sorted(int(c["api"]) for c in combos)


def _min_sdk() -> int:
    return _gradle_int("minSdk")


def _step(predicate) -> dict:
    steps = [s for s in _job()["steps"] if predicate(s)]
    assert len(steps) == 1, f"expected one matching step, found {len(steps)}"
    return steps[0]


def test_min_sdk_matches_the_workflow_api_level() -> None:
    # ANDROID_API_LEVEL builds libpiper_plus.so and selects the minSdk device.
    assert int(_doc()["env"]["ANDROID_API_LEVEL"]) == _min_sdk()


def test_pull_requests_run_target_sdk_only() -> None:
    # A pull request that changes neither android/ nor the C API.
    assert _apis("pull_request", minsdk="false") == [_gradle_int("targetSdk")]


def test_pull_requests_that_change_the_jni_surface_run_min_sdk_too() -> None:
    # #1393: a JNI signature only the API 24 runtime rejects passed API 34.
    assert _apis("pull_request", minsdk="true") == sorted({_min_sdk(), _gradle_int("targetSdk")})


@pytest.mark.parametrize(
    ("changed", "minsdk"),
    [
        ("android/piper-plus-g2p/src/main/cpp/piper_plus_g2p_jni.cpp", "true"),
        ("android/piper-plus-g2p/src/main/java/com/piperplus/g2p/PiperPlusG2pException.kt", "true"),
        ("android/piper-plus-g2p/build.gradle.kts", "true"),
        ("src/cpp/piper_plus.h", "true"),
        ("src/cpp/piper_plus_c_api.cpp", "true"),
        (".github/workflows/kotlin-g2p-ci.yml", "true"),
        ("src/cpp/openjtalk_phonemize_utils.cpp", "false"),
        ("tests/fixtures/g2p/phoneme_test_cases_golden.json", "false"),
    ],
)
def test_changes_job_selects_min_sdk_for_the_jni_surface(changed: str, minsdk: str) -> None:
    outputs = ci_job_matrix._paths_filter_outputs(_doc()["jobs"]["changes"], [changed], "pull_request")
    assert outputs == {"minsdk": minsdk}
    if minsdk == "true":
        assert (ROOT / changed).exists(), f"{changed} is not a tracked path any more"


@pytest.mark.parametrize("event", ["push", "workflow_dispatch"])
def test_changes_job_selects_min_sdk_outside_pull_requests(event: str) -> None:
    outputs = ci_job_matrix._paths_filter_outputs(_doc()["jobs"]["changes"], [], event)
    assert outputs == {"minsdk": "true"}


@pytest.mark.parametrize("event", ["push", "workflow_dispatch"])
def test_dev_push_and_dispatch_run_min_target_and_compile_sdk(event: str) -> None:
    expected = sorted({_min_sdk(), _gradle_int("targetSdk"), _gradle_int("compileSdk")})
    assert _apis(event) == expected


def test_one_device_failure_does_not_cancel_the_others() -> None:
    assert _job()["strategy"].get("fail-fast") is False


def test_static_expansion_names_one_job_per_api() -> None:
    def names(event: str) -> set[str]:
        jobs, warnings = ci_job_matrix.expand(event)
        assert not warnings, warnings
        return {j.name for j in jobs if j.workflow == WORKFLOW.name and j.job == JOB}

    # Paths ignored: the pull request touches android/ too, so minSdk runs.
    pr = names("pull_request")
    push = names("push")
    assert len(pr) == 2
    assert pr < push
    assert len(push) == 3


def test_managed_devices_cover_every_api_above_the_agp_floor() -> None:
    devices = _managed_devices()
    gmd_apis = [api for api in _apis("push") if api > GMD_MAX_REFUSED_API]
    for api in gmd_apis:
        assert devices.get(f"pixel6api{api}") == api, f"pixel6api{api} missing from {GRADLE.name}"
    # A device AGP refuses would fail the whole Gradle configuration.
    assert all(level > GMD_MAX_REFUSED_API for level in devices.values()), devices


def test_managed_device_step_skips_the_min_sdk_entry() -> None:
    step = _step(lambda s: "DebugAndroidTest" in s.get("run", "") and "managed" in s.get("name", "").lower())
    assert "pixel6api${{ matrix.api }}DebugAndroidTest" in step["run"]
    assert re.fullmatch(r"\$?\{?\{?\s*matrix\.api != env\.ANDROID_API_LEVEL\s*\}?\}?", step["if"].strip())


def test_min_sdk_runs_on_a_sha_pinned_emulator_runner() -> None:
    step = _step(lambda s: s.get("uses", "").startswith(EMULATOR_RUNNER + "@"))
    ref = step["uses"].split("@", 1)[1]
    assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{EMULATOR_RUNNER} must be pinned by commit SHA, got {ref}"
    assert re.fullmatch(r"\$?\{?\{?\s*matrix\.api == env\.ANDROID_API_LEVEL\s*\}?\}?", step["if"].strip())
    with_ = step["with"]
    assert with_["api-level"] == "${{ matrix.api }}"
    # The AAR ships x86_64 (not x86) for the emulator; AOSP like the managed devices.
    assert with_["arch"] == "x86_64"
    assert with_["target"] == "default"
    assert with_["working-directory"] == "android"
    # The action runs each script line on its own; keep the call on one line.
    assert "\n" not in with_["script"].strip()
    assert ":piper-plus-g2p:connectedDebugAndroidTest" in with_["script"]
    assert "notAnnotation=androidx.test.filters.LargeTest" in with_["script"]
    # The API 24 test APK install failed on most dev pushes (#1375): a larger
    # /data, and a retry for an install failure only, never for a failing test.
    assert with_["disk-size"] == "4096M"
    script = with_["script"]
    assert "for attempt in 1 2" in script
    assert "grep -q 'Failed to install' l3-minsdk.log" in script
    assert 'exit "$rc"' in script.split("Failed to install", 1)[1]
    assert "adb shell df /data" in script

    import json

    baseline = json.loads(BASELINE.read_text("utf-8"))
    pinned = {(e["action"], e["sha"]) for e in baseline["allowlist"]}
    assert (EMULATOR_RUNNER, ref) in pinned, "add the pin to scripts/action_sha_baseline.json"


def test_kvm_is_enabled_before_any_emulator() -> None:
    names = [s.get("name", "") for s in _job()["steps"]]
    kvm = names.index("Enable KVM")
    run_steps = [i for i, s in enumerate(_job()["steps"]) if "DebugAndroidTest" in str(s.get("run", "")) + str(s.get("with", {}).get("script", ""))]
    assert run_steps and all(kvm < i for i in run_steps)


def test_reports_upload_once_per_api() -> None:
    step = _step(lambda s: s.get("uses", "").startswith("actions/upload-artifact@"))
    assert "${{ matrix.api }}" in step["with"]["name"]
    assert step["with"]["path"].rstrip("/") == "android/piper-plus-g2p/build/reports/androidTests"


# ---------------------------------------------------------------------------
# The zero-test check, run against fake result trees.
# ---------------------------------------------------------------------------


def _bash() -> str:
    bash = shutil.which("bash")
    if os.name == "nt" or not bash:
        pytest.skip("POSIX bash is required to run the workflow step")
    return bash


def _zero_test_step() -> dict:
    return _step(lambda s: "No instrumented test ran" in s.get("run", ""))


def _write_results(root: Path, rel: str, cases: int) -> None:
    path = root / "android/piper-plus-g2p/build/outputs/androidTest-results" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f'<testcase name="t{i}" classname="C" />' for i in range(cases))
    path.write_text(f'<testsuite tests="{cases}">{body}</testsuite>', "utf-8")


def _run_check(tmp_path: Path, api: int) -> subprocess.CompletedProcess:
    step = _zero_test_step()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
    env.update({"API": str(api), "MIN_SDK_API": str(_min_sdk())})
    return subprocess.run(
        [_bash(), "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_zero_test_check_reads_the_matrix_api() -> None:
    env = _zero_test_step()["env"]
    assert env["API"] == "${{ matrix.api }}"
    assert env["MIN_SDK_API"] == "${{ env.ANDROID_API_LEVEL }}"


def test_zero_test_check_passes_for_a_managed_device_with_tests(tmp_path: Path) -> None:
    _write_results(tmp_path, "managedDevice/debug/pixel6api34/TEST-pixel6api34.xml", 3)
    result = _run_check(tmp_path, 34)
    assert result.returncode == 0, result.stdout + result.stderr


def test_zero_test_check_fails_when_only_another_device_ran_tests(tmp_path: Path) -> None:
    _write_results(tmp_path, "managedDevice/debug/pixel6api34/TEST-pixel6api34.xml", 3)
    _write_results(tmp_path, "managedDevice/debug/pixel6api35/TEST-pixel6api35.xml", 0)
    result = _run_check(tmp_path, 35)
    assert result.returncode != 0
    assert "No instrumented test ran" in result.stdout + result.stderr


def test_zero_test_check_fails_when_the_device_has_no_results(tmp_path: Path) -> None:
    result = _run_check(tmp_path, 35)
    assert result.returncode != 0


def test_zero_test_check_reads_connected_results_for_min_sdk(tmp_path: Path) -> None:
    # Managed device results must not count for the emulator-runner entry.
    _write_results(tmp_path, "managedDevice/debug/pixel6api34/TEST-pixel6api34.xml", 3)
    assert _run_check(tmp_path, _min_sdk()).returncode != 0
    _write_results(tmp_path, "connected/debug/TEST-test(AVD) - 7.0-_piper-plus-g2p-.xml", 2)
    result = _run_check(tmp_path, _min_sdk())
    assert result.returncode == 0, result.stdout + result.stderr
