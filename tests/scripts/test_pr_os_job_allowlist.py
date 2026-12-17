"""Pull requests start only the macOS / Windows jobs listed here.

GitHub's free plan runs about 20 jobs at once, 5 of them on macOS. On
2026-12-17 the open pull requests had 578 jobs waiting (92 macOS, 52 Windows)
and macOS jobs were cancelled before a runner picked them up. A pull request
now runs one representative macOS / Windows entry per matrix; a push to dev
runs every entry (docs/ci/pr-vs-dev-matrix.md).

``scripts/ci_job_matrix.py`` expands every workflow for a ``pull_request`` to
dev (path filters ignored: the worst case, a change touching every runtime)
and these tests compare the macOS / Windows jobs with ``PR_JOBS``. A new
workflow, or a new matrix entry, that adds a macOS / Windows job to pull
requests fails here: give it a pull-request ``exclude`` (and let the push to
dev run it), or add it to ``PR_JOBS`` and say why in the doc.

``DEV_PUSH_ONLY`` lists the jobs taken off pull requests. Each must still run
on a push to dev, or its coverage is gone.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)


# The macOS / Windows jobs one pull request may start (path filters ignored).
PR_JOBS = {
    "macos": {
        "ci.yml::cpp-tests / C++ Release on macos-latest",
        "ci.yml::csharp-build (macos-15, osx-arm64, false)",
        "cpp-tests.yml::iOS toolchain & PrivacyInfo smoke",
        "csharp-ci.yml::build-and-test (macos-15)",
        "g2p-python-ci.yml::test (macos-latest, 3.13)",
        "g2p-rust-ci.yml::test (macos-latest, stable)",
        "g2p-wasm-ci.yml::test (macos-latest, node 24.x)",
        "go-ci.yml::unit-test (macos-latest)",
        "python-license.yml::Wheels (macos-latest, Python 3.13)",
        "python-tests.yml::python-tests (macos-latest, 3.13)",
        # Release build: runs on a pull request only when a release file
        # changes (its paths list); the assembled xcframework needs all slices.
        "release-shared-lib.yml::Assemble piper_plus_g2p.xcframework",
        "release-shared-lib.yml::Build macos-arm64",
        "release-shared-lib.yml::Build piper-plus-g2p Apple ios-arm64",
        "release-shared-lib.yml::Build piper-plus-g2p Apple ios-arm64_x86_64-simulator",
        "release-shared-lib.yml::Build piper-plus-g2p Apple macos-arm64_x86_64",
        "rust-tests.yml::piper-plus-python build (macos-latest, 3.13)",
        "rust-tests.yml::tests (macos-latest)",
        "scripts-tests.yml::tests/scripts (macos-latest)",
        "swift-g2p-ci.yml::HelloG2P CLI smoke (swift run)",
        "swift-g2p-ci.yml::swift test (PiperPlusG2PTests, macOS)",
        "test-japanese-tts.yml::Build for Japanese TTS tests (macos-latest) / Build on macos-latest",
        "test-japanese-tts.yml::Test Japanese TTS on macos-latest",
    },
    "windows": {
        "ci.yml::cpp-tests / C++ Debug on windows-2022",
        "ci.yml::csharp-build (windows-latest, win-x64, false)",
        "contract-gates-extended.yml::contract-checks (windows-latest)",
        "csharp-ci.yml::build-and-test (windows-latest)",
        "dictionary-consistency.yml::data/dictionaries → WASM assets byte-equal (windows-latest)",
        "g2p-python-ci.yml::test (windows-latest, 3.13)",
        "g2p-rust-ci.yml::test (windows-latest, stable)",
        "g2p-wasm-ci.yml::test (windows-latest, node 24.x)",
        "go-ci.yml::unit-test (windows-latest)",
        "pua-consistency.yml::All 7 runtime PUA tables match pua.json (windows-latest)",
        "python-license.yml::Wheels (windows-latest, Python 3.13)",
        "python-tests.yml::python-tests (windows-latest, 3.13)",
        "rust-tests.yml::piper-plus-python build (windows-latest, 3.13)",
        "rust-tests.yml::tests (windows-latest)",
        "scripts-tests.yml::tests/scripts (windows-latest)",
        "swedish-lid-sync.yml::sv_function_words.json copies match Python source (windows-latest)",
        "test-japanese-tts.yml::Build for Japanese TTS tests (windows-latest) / Build on windows-latest",
        "test-japanese-tts.yml::Test Japanese TTS on windows-latest",
        "zh-en-loanword-sync.yml::zh_en_loanword.json copies match Python source (windows-latest)",
    },
}

# Jobs a pull request no longer starts. A push to dev must still run each.
DEV_PUSH_ONLY = {
    "build-all-platforms.yml::Build Matrix (macos-latest, macOS-aarch64, piper-plus-cpp-macos-aarch64) / Build on macos-latest",
    "build-all-platforms.yml::Build Matrix (windows-latest, Windows-x64, piper-plus-cpp-windows-x64) / Build on windows-latest",
    "ci.yml::cpp-tests / C++ Debug on macos-latest",
    "ci.yml::cpp-tests / C++ Release on windows-2022",
    "ci.yml::csharp-build (macos-15, osx-x64, true)",
    "ci.yml::csharp-build (ubuntu-24.04, linux-arm64, true)",
    "ci.yml::csharp-build (windows-latest, win-arm64, true)",
    "contract-gates-extended.yml::contract-checks (macos-latest)",
    "csharp-ci.yml::build-and-test (macos-latest)",
    "dictionary-consistency.yml::data/dictionaries → WASM assets byte-equal (macos-latest)",
    "g2p-python-ci.yml::test (macos-latest, 3.11)",
    "g2p-python-ci.yml::test (macos-latest, 3.12)",
    "g2p-python-ci.yml::test (macos-latest, 3.14)",
    "g2p-python-ci.yml::test (macos-latest, 3.15)",
    "g2p-python-ci.yml::test (windows-latest, 3.11)",
    "g2p-python-ci.yml::test (windows-latest, 3.12)",
    "g2p-python-ci.yml::test (windows-latest, 3.14)",
    "g2p-python-ci.yml::test (windows-latest, 3.15)",
    "g2p-rust-ci.yml::test (macos-latest, 1.88)",
    "g2p-rust-ci.yml::test (windows-latest, 1.88)",
    "go-ci.yml::build (macos-latest, darwin, arm64, piper-plus-darwin-arm64)",
    "go-ci.yml::build (windows-latest, windows, amd64, piper-plus-windows-amd64)",
    "pua-consistency.yml::All 7 runtime PUA tables match pua.json (macos-latest)",
    "python-license.yml::Wheels (macos-latest, Python 3.11)",
    "python-license.yml::Wheels (windows-latest, Python 3.11)",
    "python-tests.yml::python-tests (macos-latest, 3.11)",
    "python-tests.yml::python-tests (macos-latest, 3.12)",
    "python-tests.yml::python-tests (macos-latest, 3.14)",
    "python-tests.yml::python-tests (windows-latest, 3.11)",
    "python-tests.yml::python-tests (windows-latest, 3.12)",
    "python-tests.yml::python-tests (windows-latest, 3.14)",
    "release-shared-lib.yml::Build windows-x64",
    "rust-tests.yml::build (aarch64-apple-darwin)",
    "rust-tests.yml::build (x86_64-pc-windows-msvc)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.11)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.12)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.14)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.15)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.11)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.12)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.14)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.15)",
    "swedish-lid-sync.yml::sv_function_words.json copies match Python source (macos-latest)",
    "test-multilingual-tts.yml::Build for dictionary tests (macos-latest) / Build on macos-latest",
    "test-multilingual-tts.yml::Build for multilingual tests (macos-latest) / Build on macos-latest",
    "test-multilingual-tts.yml::Build for multilingual tests (windows-latest) / Build on windows-latest",
    "test-multilingual-tts.yml::Test Dictionary Auto-Download on macos-latest",
    "test-multilingual-tts.yml::Test Multilingual TTS on macos-latest",
    "test-multilingual-tts.yml::Test Multilingual TTS on windows-latest",
    "zh-en-loanword-sync.yml::zh_en_loanword.json copies match Python source (macos-latest)",
}


# Workflows that run on pull requests only and were not reduced: every entry
# still runs on each pull request, so they need no push to dev.
PR_ONLY_WORKFLOWS = {"cpp-tests.yml", "test-japanese-tts.yml"}


@pytest.fixture(scope="module")
def pr_jobs():
    jobs, warnings = ci_job_matrix.expand("pull_request")
    assert not warnings, warnings
    return jobs


@pytest.fixture(scope="module")
def push_jobs():
    jobs, warnings = ci_job_matrix.expand("push")
    assert not warnings, warnings
    return jobs


@pytest.mark.parametrize("os_name", ["macos", "windows"])
def test_pull_request_starts_only_the_listed_jobs(pr_jobs, os_name):
    actual = {j.key for j in pr_jobs if j.os == os_name}
    added = sorted(actual - PR_JOBS[os_name])
    removed = sorted(PR_JOBS[os_name] - actual)
    assert not added, (
        f"a pull request now starts {os_name} jobs that are not in PR_JOBS: {added}. "
        "Exclude them on pull_request so that only a push to dev runs them "
        "(docs/ci/pr-vs-dev-matrix.md), or add them to PR_JOBS with a reason."
    )
    assert not removed, f"PR_JOBS lists {os_name} jobs a pull request no longer starts: {removed}"


def test_every_pr_job_has_a_known_runner(pr_jobs):
    unknown = sorted(j.key for j in pr_jobs if j.os == "unknown")
    assert not unknown, f"runs-on not resolved to an OS: {unknown}"


def test_jobs_taken_off_pull_requests_still_run_on_dev_push(pr_jobs, push_jobs):
    on_push = {j.key for j in push_jobs}
    on_pr = {j.key for j in pr_jobs}
    lost = sorted(DEV_PUSH_ONLY - on_push)
    assert not lost, f"neither a pull request nor a push to dev runs: {lost}"
    still_on_pr = sorted(DEV_PUSH_ONLY & on_pr)
    assert not still_on_pr, f"DEV_PUSH_ONLY jobs still run on pull requests: {still_on_pr}"


def test_dev_push_runs_every_pr_macos_and_windows_job(pr_jobs, push_jobs):
    # A push to dev runs the full set; a pull request runs a subset of it.
    on_push = {j.key for j in push_jobs}
    missing = sorted(
        j.key
        for j in pr_jobs
        if j.os in ("macos", "windows") and j.key not in on_push and j.workflow not in PR_ONLY_WORKFLOWS
    )
    assert not missing, f"run on pull requests but not on a push to dev: {missing}"


# --- the expander itself ------------------------------------------------------


def test_exclude_entry_with_an_event_expression():
    matrix = {
        "os": ["ubuntu", "macos"],
        "py": ["3.11", "3.13"],
        "exclude": [
            {"os": "${{ github.event_name == 'pull_request' && 'macos' || '' }}", "py": "3.11"}
        ],
    }
    pr = ci_job_matrix.expand_matrix(matrix, ci_job_matrix._context("pull_request", {}))
    push = ci_job_matrix.expand_matrix(matrix, ci_job_matrix._context("push", {}))
    assert {(c["os"], c["py"]) for c in pr} == {("ubuntu", "3.11"), ("ubuntu", "3.13"), ("macos", "3.13")}
    assert len(push) == 4


def test_include_extends_matching_combinations_and_adds_the_rest():
    matrix = {
        "fruit": ["apple", "pear"],
        "animal": ["cat", "dog"],
        "include": [
            {"color": "green"},
            {"color": "pink", "animal": "cat"},
            {"fruit": "apple", "shape": "circle"},
            {"fruit": "banana"},
            {"fruit": "banana", "animal": "cat"},
        ],
    }
    assert ci_job_matrix.expand_matrix(matrix, {}) == [
        {"fruit": "apple", "animal": "cat", "color": "pink", "shape": "circle"},
        {"fruit": "apple", "animal": "dog", "color": "green", "shape": "circle"},
        {"fruit": "pear", "animal": "cat", "color": "pink"},
        {"fruit": "pear", "animal": "dog", "color": "green"},
        {"fruit": "banana"},
        {"fruit": "banana", "animal": "cat"},
    ]


@pytest.mark.parametrize(
    ("expr", "event", "expected"),
    [
        ("github.event_name != 'pull_request'", "pull_request", False),
        ("github.event_name != 'pull_request'", "push", True),
        ("startsWith(github.ref, 'refs/tags/') || github.event_name == 'workflow_dispatch'", "push", False),
        ("${{ needs.changes.outputs.cpp == 'true' }}", "pull_request", True),
        ("always()", "pull_request", True),
    ],
)
def test_if_evaluation(expr, event, expected):
    assert ci_job_matrix.evaluate_if(expr, ci_job_matrix._context(event, {})) is expected
