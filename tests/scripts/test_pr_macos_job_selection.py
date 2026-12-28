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
* ``python-tests.yml``, ``rust-tests.yml`` (``test`` and ``python-bindings``),
  ``csharp-ci.yml``, ``ci.yml`` (``cpp-tests``) and ``test-japanese-tts.yml``:
  a pull request runs the macOS entry only when a macOS input changes (the
  workflow, the dependency manifests and locks, the sources with a macOS
  branch, the Apple build files). The entry is left out of the matrix; a push
  to dev runs it. ``MACOS_BRANCH_SOURCES`` below checks that every source
  with a macOS branch is in the filter of the workflow that tests it.
* ``go-ci.yml`` (``unit-test``), ``g2p-python-ci.yml`` (``test``) and
  ``g2p-rust-ci.yml`` (``test``): the same, with the language's manifests and
  locks, the actions and scripts the job runs and the sources with a macOS
  branch. The G2P crate has no macOS branch, so its filter is the manifest
  and the FFI surface Swift G2P binds (the files that start
  ``swift-g2p-ci.yml``).
* ``release-shared-lib.yml``: the G2P xcframework jobs run on a G2P FFI /
  Swift input, the macOS shared-library build on a CMake file with an
  ``APPLE`` branch. ``swift-g2p-ci.yml`` starts on the Swift sources, the
  FFI surface and the fixtures its tests open, not on any G2P crate change.

Each case names changed files, the jobs a pull request starts (``runs``) and
does not start (``skips``). ``dev`` lists the skipped jobs a push to dev with
the same files must start. Keys are ``workflow::name`` of
``scripts/ci_job_matrix.py``.
"""

from __future__ import annotations

import functools
import importlib.util
import re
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
PY_MAC = "python-tests.yml::python-tests (macos-latest, 3.13)"
PY_WIN = "python-tests.yml::python-tests (windows-latest, 3.13)"
PY_LINUX = "python-tests.yml::python-tests (ubuntu-24.04, 3.13)"
RUST_MAC = "rust-tests.yml::tests (macos-latest)"
RUST_WIN = "rust-tests.yml::tests (windows-latest)"
BIND_MAC = "rust-tests.yml::piper-plus-python build (macos-latest, 3.13)"
BIND_WIN = "rust-tests.yml::piper-plus-python build (windows-latest, 3.13)"
BIND_LINUX = "rust-tests.yml::piper-plus-python build"
CS_MAC = "csharp-ci.yml::build-and-test (macos-15)"
CS_MAC_LATEST = "csharp-ci.yml::build-and-test (macos-latest)"
CS_WIN = "csharp-ci.yml::build-and-test (windows-latest)"
CS_LINUX = "csharp-ci.yml::build-and-test (ubuntu-24.04)"
CPP_MAC = "ci.yml::cpp-tests / C++ Release on macos-latest"
CPP_WIN = "ci.yml::cpp-tests / C++ Debug on windows-2022"
JA_WIN = "test-japanese-tts.yml::Build and test Japanese TTS (windows-latest) / Build on windows-latest"
JA_LINUX = "test-japanese-tts.yml::Build and test Japanese TTS (ubuntu-latest) / Build on ubuntu-latest"
SHARED_MAC = "release-shared-lib.yml::Build macos-arm64"
SHARED_LINUX = "release-shared-lib.yml::Build linux-x64"
G2P_APPLE = "release-shared-lib.yml::Build piper-plus-g2p Apple ios-arm64"
G2P_ASSEMBLE = "release-shared-lib.yml::Assemble piper_plus_g2p.xcframework"
SWIFT = "swift-g2p-ci.yml::swift test (PiperPlusG2PTests, macOS, Xcode 16.4)"
G2P_RUST_MAC = "g2p-rust-ci.yml::test (macos-latest, stable)"
G2P_RUST_WIN = "g2p-rust-ci.yml::test (windows-latest, stable)"
G2P_RUST_LINUX = "g2p-rust-ci.yml::test (ubuntu-24.04, stable)"
GO_MAC = "go-ci.yml::unit-test (macos-latest)"
GO_WIN = "go-ci.yml::unit-test (windows-latest)"
GO_LINUX = "go-ci.yml::unit-test (ubuntu-24.04)"
G2P_PY_MAC = "g2p-python-ci.yml::test (macos-latest, 3.13)"
# The Python version the macOS representative runs (docs/ci/pr-vs-dev-matrix.md).
PR_BASELINE_PYTHON = "3.13"
G2P_PY_LINUX = "g2p-python-ci.yml::test (ubuntu-latest, 3.13)"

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
        "runs": {WHEEL_MAC, WHEEL_WIN, PY_MAC},
        "skips": set(),
        "dev": set(),
    },
    "cpp-source": {
        # piper.cpp has an `__APPLE__` branch.
        "files": ["src/cpp/piper.cpp"],
        "runs": {JA_MAC, CPP_MAC, ML_LINUX, ARM64_ML},
        # The Linux build-all-platforms build is the build-piper.yml Release
        # build the Japanese / multilingual TTS jobs already run on Ubuntu,
        # so it runs on a push to dev only.
        "skips": {IOS_SMOKE, CAPI, BUILD_ALL_LINUX},
        "dev": {BUILD_ALL_LINUX},
    },
    "cmake": {
        "files": ["CMakeLists.txt"],
        "runs": {JA_MAC, CPP_MAC, SHARED_MAC, ML_LINUX, ARM64_ML},
        "skips": {IOS_SMOKE, CAPI, G2P_APPLE, G2P_ASSEMBLE, BUILD_ALL_LINUX},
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
        "runs": {CAPI, SHARED_LINUX, CPP_WIN, JA_WIN},
        "skips": {IOS_SMOKE, SHARED_MAC, G2P_APPLE, G2P_ASSEMBLE, CPP_MAC, JA_MAC},
        "dev": {SHARED_MAC, G2P_APPLE, G2P_ASSEMBLE, CPP_MAC, JA_MAC},
    },
    "rust-source": {
        "files": ["src/rust/piper-core/src/lib.rs"],
        "runs": {BIND_LINUX},
        "skips": {BUILD_ALL_LINUX, ARM64_ML, JA_MAC, ML_LINUX, RUST_MAC, BIND_MAC},
        "dev": {RUST_MAC, BIND_MAC},
    },
    "python-source": {
        "files": ["src/python_run/piper_plus/text_splitter.py"],
        "runs": {PY_LINUX},
        "skips": {PY_MAC},
        "dev": {PY_MAC},
    },
    "python-darwin-branch": {
        "files": ["src/python/piper_train/ort_utils.py"],
        "runs": {PY_MAC, PY_WIN},
        "skips": set(),
        "dev": set(),
    },
    "rust-macos-branch": {
        "files": ["src/rust/piper-core/src/device.rs"],
        "runs": {RUST_MAC, BIND_MAC},
        "skips": set(),
        "dev": set(),
    },
    "cargo-lock": {
        "files": ["src/rust/Cargo.lock"],
        "runs": {RUST_MAC, BIND_MAC},
        "skips": set(),
        "dev": set(),
    },
    "csharp-source": {
        "files": ["src/csharp/PiperPlus.Core/Ssml/SsmlParser.cs"],
        "runs": {CS_LINUX},
        "skips": {CS_MAC, CS_MAC_LATEST},
        "dev": {CS_MAC, CS_MAC_LATEST},
    },
    "csharp-lock": {
        "files": ["src/csharp/PiperPlus.Core/packages.lock.json"],
        "runs": {CS_MAC, CS_WIN},
        "skips": {CS_MAC_LATEST},
        "dev": {CS_MAC_LATEST},
    },
    "cpp-portable-source": {
        # No `__APPLE__` branch: Linux (and ci.yml's Windows Debug) on the pull request.
        "files": ["src/cpp/ssml.cpp"],
        "runs": {CPP_WIN, JA_LINUX},
        # build-all-platforms runs on a push to dev only (see cpp-source).
        "skips": {CPP_MAC, JA_MAC, BUILD_ALL_LINUX},
        "dev": {CPP_MAC, JA_MAC, BUILD_ALL_LINUX},
    },
    "g2p-ffi": {
        "files": ["src/rust/piper-plus-g2p/src/ffi.rs"],
        "runs": {G2P_APPLE, G2P_ASSEMBLE, SWIFT, G2P_RUST_MAC},
        "skips": {SHARED_MAC},
        "dev": set(),
    },
    "swift-source": {
        "files": ["Sources/PiperPlusG2P/Phonemizer.swift"],
        "runs": {SWIFT, G2P_APPLE, G2P_ASSEMBLE},
        "skips": {SHARED_MAC},
        "dev": set(),
    },
    "g2p-rust-source": {
        # The crate has no macOS branch: Linux (--all-features, the FFI
        # included) on the pull request, macOS on the push to dev.
        "files": ["src/rust/piper-plus-g2p/src/japanese.rs"],
        "runs": {G2P_RUST_LINUX},
        "skips": {G2P_RUST_MAC, SWIFT, G2P_APPLE},
        "dev": {G2P_RUST_MAC, SWIFT, G2P_APPLE},
    },
    "g2p-rust-manifest": {
        "files": ["src/rust/piper-plus-g2p/Cargo.toml"],
        "runs": {G2P_RUST_MAC, G2P_RUST_WIN, SWIFT},
        "skips": set(),
        "dev": set(),
    },
    "g2p-rust-cbindgen": {
        # The FFI surface Swift G2P binds.
        "files": ["src/rust/piper-plus-g2p/cbindgen.toml"],
        "runs": {G2P_RUST_MAC, SWIFT},
        "skips": {G2P_RUST_WIN},
        "dev": {G2P_RUST_WIN},
    },
    "g2p-rust-workflow": {
        "files": [".github/workflows/g2p-rust-ci.yml"],
        "runs": {G2P_RUST_LINUX},
        "skips": {G2P_RUST_MAC},
        "dev": {G2P_RUST_MAC},
    },
    "go-source": {
        "files": ["src/go/phonemize/japanese.go"],
        "runs": {GO_LINUX},
        "skips": {GO_MAC, GO_WIN},
        "dev": {GO_MAC, GO_WIN},
    },
    "go-darwin-branch": {
        # `case "darwin"`: the model cache under ~/Library/Caches.
        "files": ["src/go/piperplus/model_manager.go"],
        "runs": {GO_MAC, GO_WIN},
        "skips": set(),
        "dev": set(),
    },
    "go-module": {
        "files": ["src/go/go.sum"],
        "runs": {GO_MAC, GO_WIN},
        "skips": set(),
        "dev": set(),
    },
    "go-version": {
        "files": ["src/go/.go-version"],
        "runs": {GO_MAC, GO_WIN},
        "skips": set(),
        "dev": set(),
    },
    "go-workflow": {
        "files": [".github/workflows/go-ci.yml"],
        "runs": {GO_LINUX},
        "skips": {GO_MAC, GO_WIN},
        "dev": {GO_MAC, GO_WIN},
    },
    "g2p-python-source": {
        "files": ["src/python/g2p/piper_plus_g2p/spanish.py"],
        "runs": {G2P_PY_LINUX},
        "skips": {G2P_PY_MAC},
        "dev": {G2P_PY_MAC},
    },
    "g2p-python-lock": {
        "files": ["src/python/g2p/uv.lock"],
        "runs": {G2P_PY_MAC, PY_MAC},
        "skips": set(),
        "dev": set(),
    },
    "g2p-python-korean": {
        # python-mecab-ko (the ko extra) installs on Linux / macOS only.
        "files": ["src/python/g2p/piper_plus_g2p/korean.py"],
        "runs": {G2P_PY_MAC, PY_MAC},
        "skips": set(),
        "dev": set(),
    },
    "g2p-python-nltk": {
        "files": ["scripts/fetch_nltk_data.py"],
        "runs": {G2P_PY_MAC},
        "skips": set(),
        "dev": set(),
    },
    "g2p-python-workflow": {
        "files": [".github/workflows/g2p-python-ci.yml"],
        "runs": {G2P_PY_LINUX},
        "skips": {G2P_PY_MAC},
        "dev": {G2P_PY_MAC},
    },
    "g2p-fixture": {
        # The Swift tests open it (scripts/check_helper_fixture_triggers.py).
        "files": ["tests/fixtures/g2p/pt_dialect_parity.json"],
        "runs": {SWIFT},
        "skips": set(),
        "dev": set(),
    },
    # A change to the workflow alone (most add a path to `paths:`) runs
    # macOS on the push to dev, not on the pull request.
    "python-workflow": {
        "files": [".github/workflows/python-tests.yml"],
        "runs": {PY_LINUX},
        "skips": {PY_MAC},
        "dev": {PY_MAC},
    },
    "cpp-reusable-workflow": {
        "files": [".github/workflows/_build-test-cpp.yml"],
        "runs": {CPP_WIN},
        "skips": {CPP_MAC},
        "dev": {CPP_MAC},
    },
    "japanese-tts-reusable-workflow": {
        "files": [".github/workflows/build-piper.yml"],
        "runs": {JA_LINUX},
        "skips": {JA_MAC},
        "dev": {JA_MAC},
    },
    "release-workflow": {
        "files": [".github/workflows/release-shared-lib.yml"],
        "runs": {SHARED_LINUX},
        "skips": {SHARED_MAC, G2P_APPLE, G2P_ASSEMBLE},
        "dev": {SHARED_MAC, G2P_APPLE, G2P_ASSEMBLE},
    },
    "swift-workflow": {
        "files": [".github/workflows/swift-g2p-ci.yml"],
        "runs": set(),
        "skips": {SWIFT},
        "dev": {SWIFT},
    },
    "wasm-g2p": {
        "files": ["src/wasm/g2p/src/index.js"],
        "runs": {WASM.format(os="ubuntu-latest"), WASM.format(os="windows-latest")},
        "skips": {WASM.format(os="macos-latest")},
        "dev": {WASM.format(os="macos-latest")},
    },
}


def _keys(event: str, files: list[str] | None) -> set[str]:
    return set(_cached_keys(event, None if files is None else tuple(files)))


@functools.cache
def _cached_keys(event: str, files: tuple[str, ...] | None) -> frozenset[str]:
    # Each expansion parses every workflow; the cases share the static ones.
    # With the CircleCI PR offload off: an offloaded Linux job (ML_LINUX)
    # still starts for the pull request, on CircleCI instead of Actions
    # (.circleci/offload.toml, docs/ci/circleci-pilot.md).
    jobs, warnings = ci_job_matrix.expand(
        event,
        files=None if files is None else list(files),
        vars={"CIRCLECI_PR_OFFLOAD": "false"},
    )
    assert not warnings, warnings
    return frozenset(j.key for j in jobs)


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


def _tracked() -> list[str]:
    return subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()


# (workflow, job, filter) of each filter that decides whether a pull request
# runs a macOS job.
MACOS_FILTERS = [
    ("python-tests.yml", "changes", "macos"),
    ("rust-tests.yml", "changes", "macos"),
    ("csharp-ci.yml", "changes", "macos"),
    ("ci.yml", "changes", "macos-cpp"),
    ("test-japanese-tts.yml", "changes", "macos"),
    ("release-shared-lib.yml", "changes", "apple-g2p"),
    ("release-shared-lib.yml", "changes", "macos-shared"),
    ("go-ci.yml", "changes", "macos"),
    ("g2p-python-ci.yml", "changes", "macos"),
    ("g2p-rust-ci.yml", "changes", "macos"),
]


@pytest.mark.parametrize(
    ("workflow", "job", "name"),
    [
        ("python-license.yml", "changes", None),
        ("cpp-tests.yml", "changes", None),
        ("scripts-tests.yml", "changes", None),
        *MACOS_FILTERS,
    ],
)
def test_every_filter_pattern_matches_a_tracked_file(workflow: str, job: str, name: str | None) -> None:
    """A renamed input would silently stop starting its check."""
    tracked = _tracked()
    stale = [
        f"{filter_name}: {pattern}"
        for filter_name, patterns in _filters(workflow, job).items()
        if name is None or filter_name == name
        for pattern in patterns
        if not any(ci_job_matrix.paths_match([pattern], [f]) for f in tracked)
    ]
    assert stale == [], f"{workflow} filters name no tracked file"


@pytest.mark.parametrize(("workflow", "job", "name"), MACOS_FILTERS)
def test_macos_filters_leave_out_the_workflow_files(workflow: str, job: str, name: str) -> None:
    """A change to a workflow alone runs macOS on the push to dev.

    Most changes to these workflows add a path to `paths:`; before, each one
    started the macOS jobs on the pull request.
    """
    listed = [p for p in _filters(workflow, job)[name] if p.startswith(".github/workflows/")]
    assert listed == []


@pytest.mark.parametrize(("workflow", "job", "name"), MACOS_FILTERS)
def test_macos_filter_files_start_the_workflow(workflow: str, job: str, name: str) -> None:
    """A macOS input outside the workflow's own paths would never run the job."""
    trigger = ci_job_matrix._triggers(_workflow(workflow))["pull_request"]
    patterns = _filters(workflow, job)[name]
    outside = [
        f
        for f in _tracked()
        if ci_job_matrix.paths_match(patterns, [f])
        and not ci_job_matrix.path_filter_passes(trigger, [f])
    ]
    assert outside == []


# Sources with a macOS branch, and the macOS filter of the workflow that
# tests them. A new branch in another file must be added to the filter, or
# the pull request that adds it runs no macOS job.
_PY_DARWIN = r"""sys\.platform\s*==\s*["']darwin["']|==\s*["']Darwin["']"""
_CPP_APPLE = r"__APPLE__|__MACH__|TARGET_OS_"
_CMAKE_APPLE = r"\bAPPLE\b|PIPER_APPLE_EMBEDDED|CMAKE_OSX|Darwin"
MACOS_BRANCH_SOURCES = [
    # (workflow, filter, file globs, regex, files left out with a reason)
    (
        "python-tests.yml",
        "macos",
        ["src/python/**/*.py", "src/python_run/**/*.py"],
        _PY_DARWIN,
        # A benchmark script no test runs.
        {"src/python/g2p/benchmarks/bench_g2p.py"},
    ),
    (
        "rust-tests.yml",
        "macos",
        ["src/rust/piper-core/**/*.rs", "src/rust/piper-cli/**/*.rs", "src/rust/piper-python/**/*.rs"],
        r'target_os\s*=\s*"(macos|ios)"|target_vendor\s*=\s*"apple"',
        set(),
    ),
    (
        "csharp-ci.yml",
        "macos",
        ["src/csharp/**/*.cs"],
        r"OSPlatform\.OSX|IsMacOS\(",
        set(),
    ),
    ("ci.yml", "macos-cpp", ["src/cpp/**/*.c", "src/cpp/**/*.cpp", "src/cpp/**/*.h", "src/cpp/**/*.hpp"], _CPP_APPLE, set()),
    (
        "ci.yml",
        "macos-cpp",
        ["CMakeLists.txt", "cmake/**/*.cmake", "src/cpp/**/CMakeLists.txt"],
        _CMAKE_APPLE,
        # Its `APPLE` branches only skip `-ldl` on macOS; it changes with
        # almost every new C++ test.
        {"src/cpp/tests/CMakeLists.txt"},
    ),
    ("test-japanese-tts.yml", "macos", ["src/cpp/**/*.c", "src/cpp/**/*.cpp", "src/cpp/**/*.h", "src/cpp/**/*.hpp"], _CPP_APPLE, set()),
    ("test-japanese-tts.yml", "macos", ["CMakeLists.txt", "cmake/**/*.cmake"], _CMAKE_APPLE, set()),
    (
        "go-ci.yml",
        "macos",
        ["src/go/**/*.go"],
        r'GOOS\s*[!=]=\s*"darwin"|case\s+"darwin"|go:build.*\b(darwin|unix)\b',
        set(),
    ),
    (
        "g2p-python-ci.yml",
        "macos",
        ["src/python/g2p/**/*.py"],
        # Any platform branch: a `!= "win32"` branch is the macOS one too.
        r"sys\.platform|platform\.(system|mac_ver)\(",
        # A benchmark script no test runs.
        {"src/python/g2p/benchmarks/bench_g2p.py"},
    ),
]


@pytest.mark.parametrize(
    ("workflow", "name", "globs", "pattern", "left_out"),
    MACOS_BRANCH_SOURCES,
    ids=[f"{w}:{','.join(g)}" for w, _, g, _, _ in MACOS_BRANCH_SOURCES],
)
def test_sources_with_a_macos_branch_are_macos_inputs(
    workflow: str, name: str, globs: list[str], pattern: str, left_out: set[str]
) -> None:
    regex = re.compile(pattern)
    filt = _filters(workflow, "changes")[name]
    branching = [
        f
        for f in _tracked()
        if ci_job_matrix.paths_match(globs, [f])
        and regex.search((ROOT / f).read_text("utf-8", errors="replace"))
    ]
    assert branching, "the pattern finds no source; it no longer checks anything"
    missing = sorted(f for f in branching if f not in left_out and not ci_job_matrix.paths_match(filt, [f]))
    assert missing == [], f"{workflow} filter {name!r} misses sources with a macOS branch"
    stale = sorted(f for f in left_out if f not in branching)
    assert stale == [], "a left-out file no longer has a macOS branch"


def test_go_files_built_for_darwin_only_are_macos_inputs() -> None:
    """A `_darwin.go` file carries its constraint in its name, not its text."""
    filt = _filters("go-ci.yml", "changes")["macos"]
    darwin = [
        f
        for f in _tracked()
        if f.startswith("src/go/") and re.search(r"_(darwin|ios)(_[a-z0-9]+)?(_test)?\.go$", f)
    ]
    assert [f for f in darwin if not ci_job_matrix.paths_match(filt, [f])] == []


_RS_APPLE = r'target_os\s*=\s*"(macos|ios)"|target_vendor\s*=\s*"apple"|target_family|cfg!?\((not\()?(unix|windows)\)'


def test_g2p_crate_has_no_macos_branch() -> None:
    """g2p-rust-ci.yml's `macos` filter lists the manifest and the FFI surface only."""
    regex = re.compile(_RS_APPLE)
    branching = [
        f
        for f in _tracked()
        if ci_job_matrix.paths_match(["src/rust/piper-plus-g2p/**/*.rs"], [f])
        and regex.search((ROOT / f).read_text("utf-8", errors="replace"))
    ]
    assert branching == [], "add these sources to g2p-rust-ci.yml's `macos` filter"


def test_g2p_rust_macos_filter_covers_the_swift_ffi_surface() -> None:
    """The FFI files that start swift-g2p-ci.yml also start the crate's macOS test."""
    swift = ci_job_matrix._triggers(_workflow("swift-g2p-ci.yml"))["pull_request"]["paths"]
    ffi = [p for p in swift if p.startswith("src/rust/piper-plus-g2p/")]
    assert ffi, "swift-g2p-ci.yml no longer names the FFI surface"
    assert set(ffi) <= set(_filters("g2p-rust-ci.yml", "changes")["macos"])


def test_g2p_python_macos_job_adds_no_stage_to_ubuntu_and_windows() -> None:
    """Only the macOS job waits for `changes`, as scripts-tests.yml does.

    A `needs` on the whole matrix made Ubuntu and Windows queue again behind
    the filter job when few runners were free.
    """
    jobs = _workflow("g2p-python-ci.yml")["jobs"]
    assert "needs" not in jobs["test"]
    assert "macos" not in str(jobs["test"]["strategy"]["matrix"])
    assert jobs["test-macos"]["needs"] == "changes"
    assert jobs["test-macos"]["if"] == "needs.changes.outputs.macos == 'true'"


# (workflow, Linux job and its Python axis, check-name prefix, a macOS input).
# The 5 hosted macOS runners were full and about half of the dev push macOS
# jobs were cancelled before a runner picked them up, so a push to dev runs
# macOS on the pull request's representative (3.13) only and the nightly
# schedule (and a dispatch) runs every version (docs/ci/pr-vs-dev-matrix.md).
# Ubuntu and Windows keep every version on the push to dev.
MACOS_NIGHTLY_PYTHON = [
    ("g2p-python-ci.yml", "test", "python-version", "test", "src/python/g2p/uv.lock"),
    ("python-tests.yml", "test", "python-version", "python-tests", "uv.lock"),
    ("rust-tests.yml", "python-bindings", "python", "piper-plus-python build", "src/rust/Cargo.lock"),
]


@functools.cache
def _full_run_keys(event: str, workflow: str) -> frozenset[str]:
    """The jobs of ``workflow`` a ``schedule`` or a dispatch (no change) starts.

    Other workflows may leave a warning (mutation-testing's matrix reads a
    schedule-only input); only this workflow's must expand."""
    jobs, warnings = ci_job_matrix.expand(event, files=None if event == "schedule" else [])
    assert not [w for w in warnings if w.startswith(f"{workflow}:")], warnings
    return frozenset(j.key for j in jobs if j.workflow == workflow)


@pytest.mark.parametrize(("workflow", "job", "axis", "check", "macos_input"), MACOS_NIGHTLY_PYTHON)
def test_macos_python_versions_run_nightly_and_dev_push_runs_the_pr_representative(
    workflow: str, job: str, axis: str, check: str, macos_input: str
) -> None:
    versions = {str(v) for v in _workflow(workflow)["jobs"][job]["strategy"]["matrix"][axis]}
    assert PR_BASELINE_PYTHON in versions

    def on(os_name: str, keys) -> set[str]:
        prefix = f"{workflow}::{check} ({os_name}, "
        return {k.removeprefix(prefix).removesuffix(")") for k in keys if k.startswith(prefix)}

    pr = on("macos-latest", _keys("pull_request", [macos_input]))
    push = on("macos-latest", _keys("push", None))
    # The push to dev runs what the pull request runs, nothing more.
    assert pr == push == {PR_BASELINE_PYTHON}
    assert on("macos-latest", _full_run_keys("schedule", workflow)) == versions
    assert on("macos-latest", _full_run_keys("workflow_dispatch", workflow)) == versions
    # Only macOS moved to the schedule.
    assert on("windows-latest", _keys("push", None)) == versions
    triggers = ci_job_matrix._triggers(_workflow(workflow))
    assert [entry["cron"] for entry in triggers["schedule"]], "no nightly cron"


# (workflow, Linux job, macOS / Windows job). The Linux entries stay in a
# job that waits for nothing; the macOS / Windows entries move to a job that
# alone waits for `changes` and shares the steps (YAML anchor) or the called
# workflow's inputs. A `needs` on the whole matrix made the Linux entries
# queue again behind the filter job when few runners were free.
# rust-tests.yml's `test` is not split: a same-repository pull request runs
# its Ubuntu entry on CircleCI, and only `changes` may read `head.repo` to
# decide that (scripts/check_fork_pr_comment_guard.py reports a job `if:`
# that does).
# g2p-python-ci.yml has no Windows filter, so Windows stays with Ubuntu.
_MW = ("macos", "windows")
SPLIT_JOBS = [
    ("go-ci.yml", "unit-test", "unit-test-macos-windows", _MW),
    ("g2p-rust-ci.yml", "test", "test-macos-windows", _MW),
    ("g2p-python-ci.yml", "test", "test-macos", ("macos",)),
    ("python-tests.yml", "test", "test-windows-macos", _MW),
    ("rust-tests.yml", "python-bindings", "python-bindings-windows-macos", _MW),
    ("csharp-ci.yml", "build-and-test", "build-and-test-windows-macos", _MW),
    ("test-japanese-tts.yml", "build", "build-macos-windows", _MW),
    ("release-shared-lib.yml", "build-shared", "build-shared-macos-windows", _MW),
]


@pytest.mark.parametrize(("workflow", "linux", "other", "moved"), SPLIT_JOBS)
def test_linux_entries_do_not_wait_for_the_filter_job(
    workflow: str, linux: str, other: str, moved: tuple[str, ...]
) -> None:
    jobs = _workflow(workflow)["jobs"]
    assert "needs" not in jobs[linux]
    matrix = str(jobs[linux]["strategy"]["matrix"])
    assert [os for os in moved if os in matrix] == []
    assert jobs[other]["needs"] == "changes"
    assert jobs[other]["name"] == jobs[linux]["name"], "the check names must not change"
    if "uses" in jobs[linux]:
        assert (jobs[other]["uses"], jobs[other]["with"]) == (jobs[linux]["uses"], jobs[linux]["with"])
    else:
        assert jobs[other]["steps"] == jobs[linux]["steps"]
        for key in ("timeout-minutes", "permissions", "defaults", "env"):
            assert jobs[other].get(key) == jobs[linux].get(key), key


@pytest.mark.parametrize(("workflow", "linux", "other", "moved"), SPLIT_JOBS)
def test_jobs_that_waited_for_a_split_job_wait_for_both(
    workflow: str, linux: str, other: str, moved: tuple[str, ...]
) -> None:
    for name, job in _workflow(workflow)["jobs"].items():
        needs = job.get("needs") or []
        needs = [needs] if isinstance(needs, str) else needs
        if linux in needs:
            assert other in needs, f"{name} waits for {linux} only"


def test_cpp_macos_lists_are_the_same() -> None:
    """ci.yml (cpp-tests) and test-japanese-tts.yml build the same C++ sources."""

    def cpp(patterns: list[str]) -> set[str]:
        return {p for p in patterns if p == "CMakeLists.txt" or p.startswith(("cmake/", "src/cpp/"))}

    assert cpp(_filters("ci.yml", "changes")["macos-cpp"]) == cpp(
        _filters("test-japanese-tts.yml", "changes")["macos"]
    )


@pytest.mark.parametrize(
    "workflow",
    ["python-tests.yml", "rust-tests.yml", "test-japanese-tts.yml", "go-ci.yml", "g2p-python-ci.yml", "g2p-rust-ci.yml"],
)
def test_macos_filters_of_called_workflows_ask_for_no_permission(workflow: str) -> None:
    """Some are `workflow_call` targets (see python-license.yml); git diffs the base."""
    job = _workflow(workflow)["jobs"]["changes"]
    assert "permissions" not in job
    step = next(s for s in job["steps"] if "dorny/paths-filter" in str(s.get("uses", "")))
    assert step["with"].get("token") == ""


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
