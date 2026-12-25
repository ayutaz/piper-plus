"""Short macOS / Windows checks run on a pull request only when their inputs change.

On 2026-12-17 a macOS job waited 62 minutes (median) for a runner and 47% of
the pull requests' macOS jobs ran for under two minutes. A pull request now
skips the short checks whose inputs it did not change, and the C++ workflows
start only on a C++ build input (docs/ci/pr-vs-dev-matrix.md):

* ``python-license.yml``: the macOS / Windows wheel consumers run when a
  packaging input changes (build configuration, lockfiles, version, license
  files, consumer scripts). A push to dev and a release run them all.
* ``cpp-tests.yml``: the iOS toolchain smoke and the C API example compile
  run when one of the files they read changes. Their result cannot change
  while those files do not, so the workflow (pull requests only) needs no
  push to dev for them.
* ``test-arm64-multilingual.yml``, ``test-japanese-tts.yml``,
  ``test-multilingual-tts.yml``: start on a C++ build input (CMake,
  ``src/cpp``, the data CMake reads), not on another runtime's sources.
  ``build-all-platforms.yml`` builds the same on a push to dev only.
* ``g2p-wasm-ci.yml``: a pull request runs Ubuntu and Windows; a push to dev
  adds macOS.
* ``scripts-tests.yml``: a pull request runs macOS (bash 3.2, BSD tools) only
  when a shell input changes; the skipped job keeps its name, which the
  CircleCI route of the required gate accepts. Windows runs every time.

Each case names changed files, the jobs a pull request starts (``runs``) and
does not start (``skips``). ``dev`` lists the skipped jobs a push to dev with
the same files must start. Keys are ``workflow::name`` of
``scripts/ci_job_matrix.py``.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

WHEEL_MAC = "python-license.yml::Wheels (macos-latest, Python 3.13)"
WHEEL_WIN = "python-license.yml::Wheels (windows-latest, Python 3.13)"
WHEEL_LINUX = "python-license.yml::Wheels (ubuntu-24.04, Python 3.13)"
IOS_SMOKE = "cpp-tests.yml::iOS toolchain & PrivacyInfo smoke"
CAPI = "cpp-tests.yml::C-API examples compile check"
JA_MAC = "test-japanese-tts.yml::Build and test Japanese TTS (macos-latest) / Build on macos-latest"
ML_LINUX = "test-multilingual-tts.yml::Build and test multilingual TTS (ubuntu-latest) / Build on ubuntu-latest"
BUILD_ALL_LINUX = (
    "build-all-platforms.yml::Build Matrix (ubuntu-latest, Linux-x86_64, "
    "piper-plus-cpp-linux-x86_64) / Build on ubuntu-latest"
)
ARM64_ML = "test-arm64-multilingual.yml::Test Multilingual TTS on ARM64"
WASM = "g2p-wasm-ci.yml::test ({os}, node 24.x)"
SCRIPTS_MAC = "scripts-tests.yml::tests/scripts (macos-latest)"
SCRIPTS_WIN = "scripts-tests.yml::tests/scripts (windows-latest)"

CASES = {
    "python-runtime-source": {
        "files": ["src/python_run/piper_plus/voice.py"],
        "runs": {WHEEL_LINUX, SCRIPTS_WIN},
        "skips": {WHEEL_MAC, WHEEL_WIN, BUILD_ALL_LINUX, ARM64_ML, JA_MAC, ML_LINUX, SCRIPTS_MAC},
        "dev": {WHEEL_MAC, WHEEL_WIN, SCRIPTS_MAC},
    },
    "gate-script": {
        "files": ["scripts/check_required_gate.py"],
        "runs": {SCRIPTS_WIN},
        "skips": {SCRIPTS_MAC},
        "dev": {SCRIPTS_MAC},
    },
    "claude-hook": {
        "files": [".claude/hooks/guard-bash.sh"],
        "runs": {SCRIPTS_MAC, SCRIPTS_WIN},
        "skips": set(),
        "dev": set(),
    },
    "shell-script": {
        "files": ["scripts/download_ort_android.sh"],
        "runs": {SCRIPTS_MAC},
        "skips": set(),
        "dev": set(),
    },
    "python-packaging": {
        "files": ["src/python_run/pyproject.toml"],
        "runs": {WHEEL_LINUX, WHEEL_MAC, WHEEL_WIN},
        "skips": set(),
        "dev": set(),
    },
    "uv-lock": {
        "files": ["uv.lock"],
        "runs": {WHEEL_MAC, WHEEL_WIN},
        "skips": set(),
        "dev": set(),
    },
    "cpp-source": {
        "files": ["src/cpp/piper.cpp"],
        "runs": {JA_MAC, ML_LINUX, ARM64_ML},
        # The Linux build-all-platforms build is the build-piper.yml Release
        # build the Japanese / multilingual TTS jobs already run on Ubuntu,
        # so it runs on a push to dev only.
        "skips": {IOS_SMOKE, CAPI, BUILD_ALL_LINUX},
        "dev": {BUILD_ALL_LINUX},
    },
    "cmake": {
        "files": ["CMakeLists.txt"],
        "runs": {JA_MAC, ML_LINUX, ARM64_ML},
        # The Linux build-all-platforms build is the build-piper.yml Release
        # build the Japanese / multilingual TTS jobs already run on Ubuntu,
        # so it runs on a push to dev only.
        "skips": {IOS_SMOKE, CAPI, BUILD_ALL_LINUX},
        "dev": {BUILD_ALL_LINUX},
    },
    "ios-stub": {
        "files": ["src/cpp/openjtalk_ios_stub.c"],
        "runs": {IOS_SMOKE},
        "skips": {CAPI},
        "dev": set(),
    },
    "ios-toolchain": {
        "files": ["cmake/ios.toolchain.cmake"],
        "runs": {IOS_SMOKE},
        "skips": {CAPI},
        "dev": set(),
    },
    "c-api-header": {
        "files": ["src/cpp/piper_plus.h"],
        "runs": {CAPI},
        "skips": {IOS_SMOKE},
        "dev": set(),
    },
    "rust-source": {
        "files": ["src/rust/piper-core/src/lib.rs"],
        "runs": set(),
        "skips": {BUILD_ALL_LINUX, ARM64_ML, JA_MAC, ML_LINUX},
        "dev": set(),
    },
    "wasm-g2p": {
        "files": ["src/wasm/g2p/src/index.js"],
        "runs": {WASM.format(os="ubuntu-latest"), WASM.format(os="windows-latest")},
        "skips": {WASM.format(os="macos-latest")},
        "dev": {WASM.format(os="macos-latest")},
    },
}


def _keys(event: str, files: list[str] | None) -> set[str]:
    # With the CircleCI PR offload off: an offloaded Linux job (ML_LINUX)
    # still starts for the pull request, on CircleCI instead of Actions
    # (.circleci/offload.toml, docs/ci/circleci-pilot.md).
    jobs, warnings = ci_job_matrix.expand(
        event, files=files, vars={"CIRCLECI_PR_OFFLOAD": "false"}
    )
    assert not warnings, warnings
    return {j.key for j in jobs}


@pytest.mark.parametrize("case", sorted(CASES))
def test_cases_name_real_files_and_jobs(case: str) -> None:
    """A misspelt job key would make the `skips` check pass on nothing."""
    spec = CASES[case]
    missing = [f for f in spec["files"] if not (ROOT / f).exists()]
    assert missing == [], "a case names a file that no longer exists"
    every = _keys("pull_request", None) | _keys("push", None)
    assert (spec["runs"] | spec["skips"]) - every == set(), "no such job"


@pytest.mark.parametrize("case", sorted(CASES))
def test_pull_request_starts_the_checks_its_changes_need(case: str) -> None:
    spec = CASES[case]
    started = _keys("pull_request", spec["files"])
    assert spec["runs"] - started == set(), "expected on the pull request"
    assert spec["skips"] & started == set(), "not expected on the pull request"


@pytest.mark.parametrize("case", sorted(CASES))
def test_push_to_dev_starts_what_the_pull_request_skipped(case: str) -> None:
    spec = CASES[case]
    assert spec["dev"] <= spec["skips"]
    assert spec["dev"] - _keys("push", spec["files"]) == set()


def _filters(workflow: str, job: str) -> dict[str, list[str]]:
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / workflow).read_text("utf-8"))
    for step in doc["jobs"][job]["steps"]:
        if "dorny/paths-filter" in str(step.get("uses", "")):
            return yaml.safe_load(step["with"]["filters"])
    raise AssertionError(f"{workflow}:{job} has no dorny/paths-filter step")


@pytest.mark.parametrize(
    ("workflow", "job"),
    [("python-license.yml", "changes"), ("cpp-tests.yml", "changes"), ("scripts-tests.yml", "changes")],
)
def test_every_filter_pattern_matches_a_tracked_file(workflow: str, job: str) -> None:
    """A renamed input would silently stop starting its check."""
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    stale = [
        f"{name}: {pattern}"
        for name, patterns in _filters(workflow, job).items()
        for pattern in patterns
        if not any(ci_job_matrix.paths_match([pattern], [f]) for f in tracked)
    ]
    assert stale == [], f"{workflow} filters name no tracked file"


def test_cpp_tests_filters_start_the_workflow() -> None:
    """A filter path outside the workflow's own paths can never run its check."""
    doc = yaml.safe_load((ROOT / ".github/workflows/cpp-tests.yml").read_text("utf-8"))
    trigger = ci_job_matrix._triggers(doc)["pull_request"]
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    outside = [
        f
        for patterns in _filters("cpp-tests.yml", "changes").values()
        for pattern in patterns
        for f in tracked
        if ci_job_matrix.paths_match([pattern], [f])
        and not ci_job_matrix.path_filter_passes(trigger, [f])
    ]
    assert outside == []


def test_python_license_asks_for_no_permission_its_callers_lack() -> None:
    """dev-create-release.yml and g2p-python-ci.yml grant `contents` only.

    A called workflow's job that asks for more fails the caller's run, so the
    filter diffs with git (``token: ''``) instead of the pull-request API.
    """
    doc = yaml.safe_load((ROOT / ".github/workflows/python-license.yml").read_text("utf-8"))
    for name, job in doc["jobs"].items():
        assert "permissions" not in job, f"{name} asks for its own permissions"
    step = next(
        s for s in doc["jobs"]["changes"]["steps"] if "dorny/paths-filter" in str(s.get("uses", ""))
    )
    assert step["with"].get("token") == ""


def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text("utf-8"))


def test_build_piper_e2e_defaults_to_build_only() -> None:
    """build-all-platforms.yml and dev-build-all.yml pass no `e2e` and only build."""
    spec = ci_job_matrix._triggers(_workflow("build-piper.yml"))["workflow_call"]["inputs"]["e2e"]
    assert spec["default"] == "none"
    steps = _workflow("build-piper.yml")["jobs"]["build"]["steps"]
    e2e = {s["uses"]: s["if"] for s in steps if "tts-e2e" in str(s.get("uses", ""))}
    assert e2e == {
        "./.github/actions/tts-e2e-japanese": "inputs.e2e == 'japanese'",
        "./.github/actions/tts-e2e-multilingual": "inputs.e2e == 'multilingual'",
    }
    # The tests run after the package is uploaded, so a failed test keeps it.
    names = [s.get("name", s.get("uses")) for s in steps]
    assert names.index("Upload build artifact") < names.index("End-to-end test (Japanese TTS)")


@pytest.mark.parametrize(
    ("workflow", "job", "e2e"),
    [
        ("test-japanese-tts.yml", "build", "japanese"),
        ("test-multilingual-tts.yml", "build_and_test", "multilingual"),
    ],
)
def test_tts_workflows_test_in_the_build_job(workflow: str, job: str, e2e: str) -> None:
    jobs = _workflow(workflow)["jobs"]
    assert jobs[job]["uses"] == "./.github/workflows/build-piper.yml"
    assert jobs[job]["with"]["e2e"] == e2e
    # No second job per OS waits for another runner after the build.
    assert [j for j in jobs.values() if "matrix" in str(j.get("runs-on", ""))] == []


@pytest.mark.parametrize("action", ["tts-e2e-japanese", "tts-e2e-multilingual"])
def test_e2e_runs_on_the_onnx_runtime_the_package_ships(action: str) -> None:
    """The build put ONNX Runtime in /usr/local/lib; the clean test job had none."""
    doc = yaml.safe_load((ROOT / ".github" / "actions" / action / "action.yml").read_text("utf-8"))
    names = [s.get("name", "") for s in doc["runs"]["steps"]]
    remove = names.index("Remove the build's ONNX Runtime (Unix)")
    first_test = next(i for i, n in enumerate(names) if n.startswith("Run "))
    assert remove < first_test
    step = doc["runs"]["steps"][remove]
    assert "rm -f /usr/local/lib/libonnxruntime" in step["run"]
