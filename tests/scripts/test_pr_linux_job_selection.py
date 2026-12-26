"""A pull request runs the Linux jobs its changes need; a push to dev runs all.

GitHub's free plan runs about 20 jobs at once. On 2026-12-17, 417 of the 578
jobs waiting for the open pull requests were Linux jobs, so a pull request
now starts the Linux jobs of what it changed, and representative versions of
the version matrices; a push to dev runs every job
(docs/ci/pr-vs-dev-matrix.md).

Each case below names changed files and the jobs a pull request must start
(``runs``) and must not start (``skips``). Every job in ``skips`` must still
start on a push to dev with the same changes, or its coverage is gone.
``unneeded`` jobs cannot be affected by the change, so neither a pull request
nor a push to dev starts them (docs/ci/dev-push-triggers.md).
Jobs are ``workflow::name`` keys of ``scripts/ci_job_matrix.py``.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py"
)
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)


CASES = {
    "go-source": {
        "files": ["src/go/piperplus/voice.go"],
        "runs": {
            "public-base-runtime.yml::infer (go)",
            "codeql.yml::Analyze (go)",
            "go-ci.yml::docker-build (linux/amd64, amd64)",
            "go-ci.yml::unit-test (ubuntu-24.04)",
            "go-ci.yml::integration-test",
            "go-ci.yml::openjtalk",
        },
        # CodeQL already skipped the steps of an unchanged language on every
        # event but the schedule; now it starts no runner for it.
        "idle": {"codeql.yml::Analyze (python)", "codeql.yml::Analyze (csharp)"},
        "skips": {
            # The RTF benchmark is warn-only: a push to dev measures all six
            # runtimes, pull requests none.
            "multi-runtime-rtf.yml::bench (go)",
            "multi-runtime-rtf.yml::bench (python)",
            "multi-runtime-rtf.yml::bench (rust)",
            "public-base-runtime.yml::infer (python)",
            "public-base-runtime.yml::infer (cpp)",
            "go-ci.yml::docker-build (linux/arm64, arm64)",
            # Go `stable` (newer than the go.mod minimum) on a push to dev
            # only; pull requests run the pinned Go (#1105).
            "go-ci.yml::unit-test (ubuntu-24.04, go stable)",
            "go-ci.yml::integration-test (go stable)",
            "go-ci.yml::openjtalk (go stable)",
            # C++ E2E: Go files are not a C++ build input.
            "test-multilingual-tts.yml::Build and test multilingual TTS (ubuntu-latest) / Build on ubuntu-latest",
            "test-arm64-tts.yml::build-and-test / Test Linux ARM64 TTS (Native)",
        },
    },
    "android-source": {
        "files": [
            "android/piper-plus-g2p/src/main/java/com/piperplus/g2p/PiperPlusG2p.kt"
        ],
        # targetSdk on every pull request; minSdk 24 (emulator-runner) when
        # android/ changes: a JNI signature only API 24 rejects (#1393)
        # passed API 34.
        "runs": {
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 34)",
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 24)",
        },
        # API 35 on a push to dev only (#1107).
        "skips": {"kotlin-g2p-ci.yml::L3 instrumented tests (API 35)"},
    },
    "c-api": {
        # The C API the JNI glue calls.
        "files": ["src/cpp/piper_plus_c_api.cpp"],
        "runs": {
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 34)",
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 24)",
        },
        "skips": {"kotlin-g2p-ci.yml::L3 instrumented tests (API 35)"},
    },
    "cpp-g2p-not-c-api": {
        # Ships in libpiper_plus.so but is not the JNI / C API surface.
        "files": ["src/cpp/openjtalk_phonemize_utils.cpp"],
        "runs": {"kotlin-g2p-ci.yml::L3 instrumented tests (API 34)"},
        # minSdk 24 and API 35 on a push to dev only (#1107).
        "skips": {
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 24)",
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 35)",
        },
        # :piper-plus (the TTS module) is not built by the G2P jobs.
        "unneeded": {"kotlin-g2p-ci.yml::piper-plus JVM unit tests"},
    },
    "android-tts-source": {
        "files": ["android/piper-plus/src/main/java/com/piperplus/PiperPlus.kt"],
        # The JVM unit tests of :piper-plus (#1416), on a pull request and a
        # push to dev alike.
        "runs": {"kotlin-g2p-ci.yml::piper-plus JVM unit tests"},
        "skips": set(),
        # The G2P jobs build and test :piper-plus-g2p and libpiper_plus.so only.
        "unneeded": {
            "kotlin-g2p-ci.yml::Native arm64-v8a",
            "kotlin-g2p-ci.yml::L1 unit tests",
            "kotlin-g2p-ci.yml::Build AAR + L5 ABI gate",
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 34)",
            "kotlin-g2p-ci.yml::L2 JVM JNI smoke (Linux x86_64)",
            "kotlin-g2p-ci.yml::ASan C API GTest",
            "kotlin-g2p-ci.yml::Sample app assembleDebug",
            "kotlin-g2p-ci.yml::Package Android (all ABIs)",
        },
    },
    "android-shared-gradle": {
        "files": ["android/build.gradle.kts"],
        # The root build configures both modules, and the Gradle build sets
        # minSdk, so L3 runs on API 24 too (the `minsdk` filter).
        "runs": {
            "kotlin-g2p-ci.yml::piper-plus JVM unit tests",
            "kotlin-g2p-ci.yml::L1 unit tests",
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 34)",
            "kotlin-g2p-ci.yml::L3 instrumented tests (API 24)",
        },
        "skips": set(),
    },
    "g2p-wasm-source": {
        "files": ["src/wasm/g2p/src/index.js"],
        "runs": {"g2p-wasm-ci.yml::test (ubuntu-latest, node 24.x)"},
        # Node 26 (newer than the engines floor) on a push to dev only (#1105).
        "skips": {"g2p-wasm-ci.yml::test (ubuntu-latest, node 26.x)"},
    },
    "openjtalk-web-source": {
        "files": ["src/wasm/openjtalk-web/src/index.js"],
        "runs": {
            "test-webassembly.yml::test-openjtalk-web (node 24.x)",
            "public-base-runtime.yml::infer (wasm)",
        },
        # Node 26 (newer than the engines floor) on a push to dev only (#1105).
        "skips": {
            "test-webassembly.yml::test-openjtalk-web (node 26.x)",
            "public-base-runtime.yml::infer (python)",
        },
    },
    "go-dependencies": {
        "files": ["src/go/go.sum"],
        "runs": {"security-audit.yml::govulncheck (Go)"},
        "skips": {
            "security-audit.yml::pip-audit (Python)",
            "security-audit.yml::cargo-audit (Rust)",
            "security-audit.yml::trivy-docker (python-inference)",
        },
    },
    "python-training": {
        "files": ["src/python/piper_train/vits/lightning.py"],
        "runs": {
            # The two Python images whose PR checks run the training code.
            "docker-build.yml::build-python-inference",
            "docker-build.yml::build-webui",
            "python-tests.yml::python-tests (ubuntu-24.04, 3.11)",
            "python-tests.yml::python-tests (ubuntu-24.04, 3.13)",
            "python-tests.yml::python-tests (ubuntu-24.04, 3.14)",
            # The CPU training pipeline on the baseline CPython.
            "training-smoke.yml::training-smoke (ubuntu-24.04, 3.13, CPU)",
        },
        "skips": {
            # The newest CPython runs the pipeline on a push to dev (#987).
            "training-smoke.yml::training-smoke (ubuntu-24.04, 3.14, CPU)",
            "docker-build.yml::build-cpp-dev",
            "docker-build.yml::build-cpp-inference (amd64)",
            # Build-only images: on a pull request only when their Dockerfile
            # or a dependency manifest changes.
            "docker-build.yml::build-python-train",
            "docker-build.yml::build-python-inference-cpu",
            "docker-build.yml::build-wyoming",
            "docker-build.yml::build-distroless-trials (python-inference-cpu, amd64)",
            "docker-build.yml::build-distroless-trials (webui, amd64)",
            "python-tests.yml::python-tests (ubuntu-24.04, 3.12)",
        },
        # The audio parity dumps run python_run, not the training code.
        "unneeded": {"runtime-parity-deep.yml::dump-python"},
    },
    "runtime-tests-only": {
        "files": ["src/rust/piper-core/tests/test_streaming.rs"],
        "runs": {"rust-tests.yml::tests (ubuntu-24.04)"},
        "skips": set(),
        # A test file does not change the audio a runtime writes.
        "unneeded": {
            "runtime-parity-deep.yml::compare",
            "public-base-runtime.yml::prepare",
        },
    },
    "csharp-source": {
        "files": ["src/csharp/PiperPlus.Cli/Program.cs"],
        # The de-DE job runs on every pull request too: a culture bug (a
        # number parsed with the current culture) is not OS-specific.
        "runs": {
            "csharp-ci.yml::build-and-test (ubuntu-24.04)",
            "csharp-ci.yml::build-and-test (ubuntu-24.04, de-DE)",
            "public-base-runtime.yml::infer (csharp)",
        },
        "skips": {
            "public-base-runtime.yml::infer (rust)",
            "public-base-runtime.yml::infer (python)",
        },
    },
    "csharp-embedded-g2p-data": {
        # PiperPlus.Cli.csproj embeds these Rust G2P data files.
        "files": ["src/rust/piper-plus-g2p/data/cmudict_data.json"],
        "runs": {
            "public-base-runtime.yml::infer (csharp)",
            "public-base-runtime.yml::infer (rust)",
        },
        "skips": {"public-base-runtime.yml::infer (go)"},
    },
    "python-runtime-source": {
        "files": ["src/python_run/piper_plus/voice.py"],
        "runs": {"public-base-runtime.yml::infer (python)"},
        "skips": {
            "public-base-runtime.yml::infer (rust)",
            "public-base-runtime.yml::infer (go)",
            "public-base-runtime.yml::infer (csharp)",
            "public-base-runtime.yml::infer (cpp)",
            "public-base-runtime.yml::infer (wasm)",
        },
    },
    "python-runtime-tests-only": {
        # A runtime's tests do not change what its CLI does.
        "files": ["src/python_run/tests/test_audio_result.py"],
        "runs": set(),
        "skips": set(),
        "unneeded": {"public-base-runtime.yml::prepare"},
    },
    "cmake-module": {
        "files": ["cmake/OnnxRuntime.cmake"],
        "runs": {"public-base-runtime.yml::infer (cpp)"},
        "skips": {"public-base-runtime.yml::infer (go)"},
    },
    "wasm-g2p-package": {
        # openjtalk-web imports @piper-plus/g2p from ../g2p in this job.
        "files": ["src/wasm/g2p/src/ssml.js"],
        "runs": {"public-base-runtime.yml::infer (wasm)"},
        "skips": {"public-base-runtime.yml::infer (python)"},
    },
    "rust-source": {
        "files": ["src/rust/piper-core/src/lib.rs"],
        "runs": {
            "rust-tests.yml::clippy",
            "rust-tests.yml::tests (ubuntu-24.04)",
            # The Rust CLI runs the public base (Issue #1442: only Go and C++
            # sources started this workflow).
            "public-base-runtime.yml::infer (rust)",
        },
        # clippy builds the same `--workspace --all-features` and denies warnings.
        "skips": {
            "rust-tests.yml::cargo check",
            # The other runtimes' public base inference: a push to dev.
            "public-base-runtime.yml::infer (python)",
            "public-base-runtime.yml::infer (go)",
            "public-base-runtime.yml::infer (csharp)",
            "public-base-runtime.yml::infer (cpp)",
            "public-base-runtime.yml::infer (wasm)",
        },
    },
    "rust-python-bindings": {
        # Not in the piper-plus-cli build the public base job runs.
        "files": ["src/rust/piper-python/src/lib.rs"],
        "runs": set(),
        "skips": set(),
        "unneeded": {"public-base-runtime.yml::prepare"},
    },
    "cpp-source": {
        "files": ["src/cpp/main.cpp"],
        "runs": {
            "test-multilingual-tts.yml::Build and test multilingual TTS (ubuntu-latest) / Build on ubuntu-latest",
            "test-japanese-tts.yml::Build and test Japanese TTS (ubuntu-latest) / Build on ubuntu-latest",
            "test-arm64-tts.yml::build-and-test / ARM64 archive on Debian bullseye (QEMU)",
            "test-arm64-tts.yml::build-and-test / ARM64 archive on Debian trixie (QEMU)",
            "parity-hub.yml::parity",
            "runtime-parity-deep.yml::dump-cpp",
        },
        "skips": {
            "test-arm64-tts.yml::build-and-test / ARM64 archive on Debian bookworm (QEMU)",
            # The native C++ builds above test the sources on a pull request;
            # a push to dev rebuilds and publishes the cpp-inference image.
            "docker-build.yml::build-cpp-inference (amd64)",
        },
        # One job runs every contract check (parity-hub.yml). The other
        # images do not copy src/cpp/, on a pull request or a push to dev.
        "unneeded": {
            "parity-hub.yml::parity (cli-flag)",
            "docker-build.yml::build-cpp-dev",
            "docker-build.yml::build-python-train",
            "docker-build.yml::build-webui",
        },
    },
    "docker-build-workflow": {
        "files": [".github/workflows/docker-build.yml"],
        # The two images with the most PR checks of their build.
        "runs": {
            "docker-build.yml::build-python-inference",
            "docker-build.yml::build-cpp-inference (amd64)",
            "docker-build.yml::trivy-image-scan",
        },
        "skips": {
            "docker-build.yml::build-python-train",
            "docker-build.yml::build-python-inference-cpu",
            "docker-build.yml::build-wyoming",
            "docker-build.yml::build-webui",
            "docker-build.yml::build-cpp-dev",
            "docker-build.yml::build-distroless-trials (python-inference-cpu, amd64)",
            "docker-build.yml::build-distroless-trials (cpp-inference, amd64)",
            "docker-build.yml::build-distroless-trials (webui, amd64)",
        },
    },
    "training-smoke-test": {
        "files": ["src/python/smoke_tests/test_training_smoke.py"],
        # Preprocess -> train -> resume -> fine-tune -> export -> infer on
        # CPU. A pull request runs the baseline CPython; a push to dev adds
        # the newest one (#987). The breakage the extra version guards
        # against (a torch / Lightning / numba wheel for the new CPython) is
        # not one a pull request brings in.
        "runs": {"training-smoke.yml::training-smoke (ubuntu-24.04, 3.13, CPU)"},
        "skips": {"training-smoke.yml::training-smoke (ubuntu-24.04, 3.14, CPU)"},
    },
    "python-tests-only": {
        "files": ["src/python/tests/test_freeze_dp.py"],
        "runs": {"python-tests.yml::python-tests (ubuntu-24.04, 3.13)"},
        # No image installs or runs the Python tests (they are copied with
        # src/python/); a push to dev builds every image.
        "skips": {
            "docker-build.yml::build-python-inference",
            "docker-build.yml::build-webui",
        },
    },
}


def _offloaded() -> set[str]:
    """``<workflow file>::<job>`` of the jobs .circleci/offload.toml moves to
    CircleCI. A same-repository pull request runs them there, not on Actions
    (docs/ci/circleci-pilot.md, PR offload)."""
    root = Path(__file__).resolve().parents[2]
    by_name = {}
    for wf in (root / ".github" / "workflows").glob("*.yml"):
        doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("name"), str):
            by_name[doc["name"]] = wf.name
    entries = tomllib.loads(
        (root / ".circleci" / "offload.toml").read_text(encoding="utf-8")
    )["job"]
    return {f"{by_name[e['workflow']]}::{e['gha_job']}" for e in entries}


def _keys(event: str, files: list[str]) -> set[str]:
    jobs, warnings = ci_job_matrix.expand(event, files=files)
    assert not warnings, warnings
    return {j.key for j in jobs}


@pytest.mark.parametrize("case", sorted(CASES))
def test_pull_request_starts_the_jobs_its_changes_need(case: str) -> None:
    spec = CASES[case]
    started = _keys("pull_request", spec["files"])
    # An offloaded job runs on CircleCI for a same-repository pull request.
    assert spec["runs"] - started - _offloaded() == set(), (
        "expected on the pull request"
    )
    assert spec["skips"] & started == set(), "expected on a push to dev only"
    assert spec.get("idle", set()) & started == set(), "nothing to analyze"
    assert spec.get("unneeded", set()) & started == set(), "not affected by the change"


@pytest.mark.parametrize("case", sorted(CASES))
def test_push_to_dev_still_starts_what_pull_requests_skip(case: str) -> None:
    spec = CASES[case]
    pushed = _keys("push", spec["files"])
    assert spec["skips"] - pushed == set()
    assert spec["runs"] - pushed == set()
    assert spec.get("unneeded", set()) & pushed == set(), "not affected by the change"


# Workflows that pick their jobs from the changed files, and the jobs that run
# whatever changed (the selector, checks of the workflow itself, the summary).
SELECTING = {
    "docker-build.yml": {"changes", "trivy-image-scan"},
    "security-audit.yml": {"changes", "dependency-review"},
    "public-base-runtime.yml": {"prepare", "summarize"},
    "cli-help-extract.yml": {"select", "drift-check"},
    "kotlin-g2p-ci.yml": {"changes"},
}


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return out.stdout.split()


@pytest.mark.parametrize("workflow", sorted(SELECTING))
def test_every_file_that_starts_a_selecting_workflow_selects_a_job(
    workflow: str,
) -> None:
    """A filter list that misses a path would start the workflow and run nothing."""
    path = ROOT / ".github" / "workflows" / workflow
    doc = yaml.safe_load(path.read_text("utf-8"))
    trigger = ci_job_matrix._triggers(doc)["pull_request"]
    idle = []
    for name in _tracked_files():
        if not ci_job_matrix.path_filter_passes(trigger, [name]):
            continue
        warnings: list[str] = []
        # With the PR offload off: the selected job may run on CircleCI
        # instead (.circleci/offload.toml), which is not a missing path.
        jobs = ci_job_matrix._jobs_of(
            path,
            doc,
            "pull_request",
            {},
            "",
            warnings,
            [name],
            vars={"CIRCLECI_PR_OFFLOAD": "false"},
        )
        assert not warnings, warnings
        if not {j.job for j in jobs} - SELECTING[workflow]:
            idle.append(name)
    assert idle == [], f"{workflow} starts and selects no job for these files"
