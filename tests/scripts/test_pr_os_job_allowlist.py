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
on a push to dev, or its coverage is gone. ``NIGHTLY_ONLY`` lists the jobs
taken off the push to dev as well (macOS Python versions); each must run on
the nightly schedule and on a dispatch.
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
        # The jobs marked "macOS input" run on a pull request only when a file
        # whose behaviour can differ on macOS changes (a `changes` job's
        # filter; tests/scripts/test_pr_macos_job_selection.py).
        # macOS input (filter `macos-cpp`).
        "ci.yml::cpp-tests / C++ Release on macos-latest",
        # Runs only when an iOS smoke input changes (dorny/paths-filter).
        "cpp-tests.yml::iOS toolchain & PrivacyInfo smoke",
        # macOS input.
        "csharp-ci.yml::build-and-test (macos-15)",
        # macOS input.
        "g2p-python-ci.yml::test (macos-latest, 3.13)",
        # macOS input (the crate manifest and the FFI surface Swift G2P binds).
        "g2p-rust-ci.yml::test (macos-latest, stable)",
        # macOS input.
        "go-ci.yml::unit-test (macos-latest)",
        # Runs only when a packaging input changes (dorny/paths-filter).
        "python-license.yml::Wheels (macos-latest, Python 3.13)",
        # macOS input.
        "python-tests.yml::python-tests (macos-latest, 3.13)",
        # Release build: runs on a pull request only when a release file
        # changes (its paths list), and the macOS jobs only on their macOS
        # input (filters `apple-g2p` / `macos-shared`); the assembled
        # xcframework needs all slices.
        "release-shared-lib.yml::Assemble piper_plus_g2p.xcframework",
        "release-shared-lib.yml::Build macos-arm64",
        "release-shared-lib.yml::Build piper-plus-g2p Apple ios-arm64",
        "release-shared-lib.yml::Build piper-plus-g2p Apple ios-arm64_x86_64-simulator",
        "release-shared-lib.yml::Build piper-plus-g2p Apple macos-arm64_x86_64",
        # macOS input (both jobs read one filter).
        "rust-tests.yml::piper-plus-python build (macos-latest, 3.13)",
        "rust-tests.yml::tests (macos-latest)",
        # Runs only when a shell input changes (dorny/paths-filter).
        "scripts-tests.yml::tests/scripts (macos-latest)",
        # Starts on the Swift sources, the FFI surface and the fixtures its
        # tests open (its pull_request paths).
        "swift-g2p-ci.yml::swift test (PiperPlusG2PTests, macOS, Xcode 16.4)",
        # macOS input.
        "test-japanese-tts.yml::Build and test Japanese TTS (macos-latest) / Build on macos-latest",
    },
    "windows": {
        # The jobs marked "Windows input" run on a pull request only when a
        # file whose behaviour can differ on Windows changes (a `changes`
        # job's filter; tests/scripts/test_pr_windows_job_selection.py).
        # Every C++ change: MSVC / Debug CRT failures came from any file.
        "ci.yml::cpp-tests / C++ Debug on windows-2022",
        "contract-gates-extended.yml::contract-checks (windows-latest)",
        # Windows input.
        "csharp-ci.yml::build-and-test (windows-latest)",
        "g2p-python-ci.yml::test (windows-latest, 3.13)",
        # Windows input (the crate manifest).
        "g2p-rust-ci.yml::test (windows-latest, stable)",
        "g2p-wasm-ci.yml::test (windows-latest, node 24.x)",
        # Windows input.
        "go-ci.yml::unit-test (windows-latest)",
        # Runs only when a packaging input changes (dorny/paths-filter).
        "python-license.yml::Wheels (windows-latest, Python 3.13)",
        # Windows input.
        "python-tests.yml::python-tests (windows-latest, 3.13)",
        # Windows input (filters `windows-bindings` / `windows`).
        "rust-tests.yml::piper-plus-python build (windows-latest, 3.13)",
        "rust-tests.yml::tests (windows-latest)",
        "scripts-tests.yml::tests/scripts (windows-latest)",
        "sync-gates.yml::Sync gates (windows-latest)",
        # Windows input.
        "test-japanese-tts.yml::Build and test Japanese TTS (windows-latest) / Build on windows-latest",
    },
}

# Jobs a pull request no longer starts. A push to dev must still run each.
DEV_PUSH_ONLY = {
    "build-all-platforms.yml::Build Matrix (macos-latest, macOS-aarch64, piper-plus-cpp-macos-aarch64) / Build on macos-latest",
    "build-all-platforms.yml::Build Matrix (windows-latest, Windows-x64, piper-plus-cpp-windows-x64) / Build on windows-latest",
    "ci.yml::cpp-tests / C++ Debug on macos-latest",
    "ci.yml::cpp-tests / C++ Release on windows-2022",
    "contract-gates-extended.yml::contract-checks (macos-latest)",
    "csharp-ci.yml::build-and-test (macos-latest)",
    "g2p-python-ci.yml::test (windows-latest, 3.11)",
    "g2p-python-ci.yml::test (windows-latest, 3.12)",
    "g2p-python-ci.yml::test (windows-latest, 3.14)",
    "g2p-python-ci.yml::test (windows-latest, 3.15)",
    "g2p-rust-ci.yml::test (macos-latest, 1.88)",
    "g2p-rust-ci.yml::test (windows-latest, 1.88)",
    "g2p-wasm-ci.yml::test (macos-latest, node 24.x)",
    # Node 26 (newer than the engines floor) runs on a push to dev only (#1105).
    "g2p-wasm-ci.yml::test (macos-latest, node 26.x)",
    "g2p-wasm-ci.yml::test (windows-latest, node 26.x)",
    "go-ci.yml::build (macos-latest, darwin, arm64, piper-plus-darwin-arm64)",
    "go-ci.yml::build (windows-latest, windows, amd64, piper-plus-windows-amd64)",
    "python-license.yml::Wheels (macos-latest, Python 3.11)",
    "python-license.yml::Wheels (windows-latest, Python 3.11)",
    "python-tests.yml::python-tests (windows-latest, 3.11)",
    "python-tests.yml::python-tests (windows-latest, 3.12)",
    "python-tests.yml::python-tests (windows-latest, 3.14)",
    "release-shared-lib.yml::Build windows-x64",
    "rust-tests.yml::build (aarch64-apple-darwin)",
    "rust-tests.yml::build (x86_64-pc-windows-msvc)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.11)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.12)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.14)",
    "rust-tests.yml::piper-plus-python build (windows-latest, 3.15)",
    "sync-gates.yml::Sync gates (macos-latest)",
    # The swift-tools-version floor (Xcode 16.0) and the newest Xcode (26.3)
    # run on a push to dev only (#1107).
    "swift-g2p-ci.yml::swift test (PiperPlusG2PTests, macOS, Xcode 16.0)",
    "swift-g2p-ci.yml::swift test (PiperPlusG2PTests, macOS, Xcode 26.3)",
    "test-multilingual-tts.yml::Build and test multilingual TTS (macos-latest) / Build on macos-latest",
    "test-multilingual-tts.yml::Build and test multilingual TTS (windows-latest) / Build on windows-latest",
}


# Jobs neither a pull request nor a push to dev starts: the macOS Python
# versions other than 3.13 of these three workflows. The 5 hosted macOS
# runners were full and about half of the dev push macOS jobs were cancelled
# before a runner picked them up, so a push to dev runs the pull request's
# representative (3.13) and the nightly schedule (and a dispatch) runs every
# version (docs/ci/pr-vs-dev-matrix.md). Each must still run on the schedule.
NIGHTLY_ONLY = {
    "g2p-python-ci.yml::test (macos-latest, 3.11)",
    "g2p-python-ci.yml::test (macos-latest, 3.12)",
    "g2p-python-ci.yml::test (macos-latest, 3.14)",
    "g2p-python-ci.yml::test (macos-latest, 3.15)",
    "python-tests.yml::python-tests (macos-latest, 3.11)",
    "python-tests.yml::python-tests (macos-latest, 3.12)",
    "python-tests.yml::python-tests (macos-latest, 3.14)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.11)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.12)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.14)",
    "rust-tests.yml::piper-plus-python build (macos-latest, 3.15)",
}


# Workflows that run on pull requests only and were not reduced: every entry
# still runs on each pull request, so they need no push to dev.
PR_ONLY_WORKFLOWS = {"cpp-tests.yml"}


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


def _expand_nightly_workflows(event):
    workflows = {key.split("::", 1)[0] for key in NIGHTLY_ONLY}
    jobs, warnings = ci_job_matrix.expand(event)
    relevant = [w for w in warnings if w.split(":", 1)[0] in workflows]
    assert not relevant, relevant
    return [j for j in jobs if j.workflow in workflows]


@pytest.fixture(scope="module")
def schedule_jobs():
    return _expand_nightly_workflows("schedule")


@pytest.fixture(scope="module")
def dispatch_jobs():
    return _expand_nightly_workflows("workflow_dispatch")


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


def test_macos_python_versions_taken_off_dev_push_run_nightly(
    pr_jobs, push_jobs, schedule_jobs, dispatch_jobs
):
    on_schedule = {j.key for j in schedule_jobs}
    lost = sorted(NIGHTLY_ONLY - on_schedule)
    assert not lost, f"neither a pull request, a push to dev nor the schedule runs: {lost}"
    not_on_dispatch = sorted(NIGHTLY_ONLY - {j.key for j in dispatch_jobs})
    assert not not_on_dispatch, f"a dispatch must run the nightly entries too: {not_on_dispatch}"
    still_started = sorted(NIGHTLY_ONLY & ({j.key for j in pr_jobs} | {j.key for j in push_jobs}))
    assert not still_started, f"NIGHTLY_ONLY jobs still run on a pull request or a push to dev: {still_started}"


def test_schedule_runs_every_dev_push_job_of_the_nightly_workflows(push_jobs, schedule_jobs):
    workflows = {key.split("::", 1)[0] for key in NIGHTLY_ONLY}
    on_schedule = {j.key for j in schedule_jobs}
    missing = sorted(j.key for j in push_jobs if j.workflow in workflows and j.key not in on_schedule)
    assert not missing, f"run on a push to dev but not on the nightly schedule: {missing}"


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


def test_schedule_is_expanded_on_dev():
    # A schedule runs on the default branch (dev) and has no paths.
    ctx = ci_job_matrix._context("schedule", {})
    assert (ctx["github"]["event_name"], ctx["github"]["ref"]) == ("schedule", "refs/heads/dev")
    nightly = {"on": {"schedule": [{"cron": "23 17 * * *"}], "push": {"branches": ["dev"]}}}
    assert ci_job_matrix.starts_on(nightly, "schedule")
    assert not ci_job_matrix.starts_on({"on": {"push": {"branches": ["dev"]}}}, "schedule")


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
