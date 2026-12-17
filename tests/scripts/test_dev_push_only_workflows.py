"""Workflows taken off pull requests must still run on a push to dev.

clang-tidy and cppcheck are continue-on-error, RTF Regression is warn-only
and compared against the baseline only on dev, and Android Build builds what
kotlin-g2p-ci's build-native builds on every C++ pull request. None of them
could decide a merge, so pull requests no longer start them
(docs/ci/pr-vs-dev-matrix.md). Their coverage now comes from the push to dev,
where dev-failure-notifier files a ``[ci-failure]`` issue when one fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"

DEV_PUSH_ONLY = {
    "android-build.yml": "Android Build",
    "clang-tidy.yml": "clang-tidy",
    "cppcheck.yml": "cppcheck",
    "rtf-regression.yml": "RTF Regression",
}


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _trigger(doc: dict) -> dict:
    trigger = doc.get(True, doc.get("on"))
    assert isinstance(trigger, dict)
    return trigger


@pytest.mark.parametrize("name", sorted(DEV_PUSH_ONLY))
def test_not_started_by_pull_requests(name):
    trigger = _trigger(_load(name))
    assert "pull_request" not in trigger
    assert "pull_request_target" not in trigger


@pytest.mark.parametrize("name", sorted(DEV_PUSH_ONLY))
def test_runs_on_a_push_to_dev_and_on_dispatch(name):
    trigger = _trigger(_load(name))
    assert "dev" in trigger["push"]["branches"]
    assert "workflow_dispatch" in trigger
    # A change to the workflow itself must re-run it after the merge.
    assert f".github/workflows/{name}" in trigger["push"]["paths"]


@pytest.mark.parametrize("name", sorted(DEV_PUSH_ONLY))
def test_a_dev_failure_files_an_issue(name):
    notifier = _trigger(_load("dev-failure-notifier.yml"))["workflow_run"]
    listed = {entry.replace("\\+", "+") for entry in notifier["workflows"]}
    assert _load(name)["name"] == DEV_PUSH_ONLY[name]
    assert DEV_PUSH_ONLY[name] in listed


def test_android_build_matches_kotlin_build_native():
    """The pull request build lives in kotlin-g2p-ci's build-native job."""
    android = _load("android-build.yml")
    kotlin = _load("kotlin-g2p-ci.yml")
    native = kotlin["jobs"]["build-native"]
    build = android["jobs"]["build-android"]
    assert native["strategy"]["matrix"]["abi"] == build["strategy"]["matrix"]["abi"]
    for key in ("ANDROID_NDK_VERSION", "ANDROID_API_LEVEL", "ONNXRUNTIME_VERSION"):
        assert kotlin["env"][key] == build["env"][key], key
    pr_paths = _trigger(kotlin)["pull_request"]["paths"]
    for path in ("src/cpp/**", "CMakeLists.txt", "cmake/**",
                 "scripts/install_onnxruntime_nuget.sh",
                 "scripts/download_ort_android.sh"):
        assert path in pr_paths, path

    def configure(job: dict) -> str:
        return next(s["run"] for s in job["steps"] if s.get("name") == "Configure CMake")

    for flag in ("-DPIPER_PLUS_BUILD_SHARED=ON", "-DBUILD_TESTS=OFF",
                 "-DCMAKE_BUILD_TYPE=Release", "-DANDROID_ARM_NEON=ON"):
        assert flag in configure(build) and flag in configure(native), flag


def test_clang_tidy_has_no_pull_request_step():
    steps = _load("clang-tidy.yml")["jobs"]["clang-tidy"]["steps"]
    for step in steps:
        assert "pull_request" not in str(step.get("if", "")), step.get("name")
        assert "BASE_SHA" not in str(step.get("env", {})), step.get("name")


def test_rtf_regression_has_no_pull_request_branch():
    text = (WORKFLOWS / "rtf-regression.yml").read_text(encoding="utf-8")
    assert "pull_request" not in text.replace("pull_request trigger", "")
    job = _load("rtf-regression.yml")["jobs"]["benchmark"]
    assert "pull-requests" not in job["permissions"]
