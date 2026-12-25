"""Windows jobs run on a pull request only when a Windows input changes.

Most changes to a runtime behave the same on Windows as on Linux, and the
Windows entries of the runtime test matrices were the slowest jobs a pull
request waited for. A pull request now runs the Windows entry of these jobs
only when a file whose behaviour can differ on Windows changes (the
dependency manifests and locks, the actions and scripts the job runs, the
sources with a Windows branch, Windows path / line-ending / file-locking
handling). A push to dev runs every entry (docs/ci/pr-vs-dev-matrix.md):

* ``python-tests.yml``: ``python-tests (windows-latest, 3.13)``.
* ``rust-tests.yml``: ``tests (windows-latest)`` (filter ``windows``) and
  ``piper-plus-python build (windows-latest, 3.13)`` (``windows-bindings``).
  A same-repository pull request runs the Ubuntu entry of ``tests`` on
  CircleCI, so the job is skipped by ``if:`` when macOS and Windows are left
  out too (an empty matrix fails the run); ``build`` accepts that skip.
* ``csharp-ci.yml``: ``build-and-test (windows-latest)``.
* ``go-ci.yml``: ``unit-test (windows-latest)``.
* ``g2p-rust-ci.yml``: ``test (windows-latest, stable)``.
* ``test-japanese-tts.yml``: the Windows build and test.

Not changed: ci.yml's ``C++ Debug on windows-2022`` (MSVC, the Debug CRT,
CMake 3.x and Debug timeouts broke there from changes to any file),
scripts-tests.yml's Windows job (most pull requests change a gate, and the
CircleCI route of the required gate names it) and the one-minute gates.

Each case names changed files, the Windows jobs a pull request starts
(``runs``) and does not start (``skips``). ``dev`` lists the skipped jobs a
push to dev with the same files must start. Keys are ``workflow::name`` of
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
WORKFLOWS = ROOT / ".github" / "workflows"
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

PY_WIN = "python-tests.yml::python-tests (windows-latest, 3.13)"
PY_LINUX = "python-tests.yml::python-tests (ubuntu-24.04, 3.13)"
RUST_WIN = "rust-tests.yml::tests (windows-latest)"
RUST_BUILD_LINUX = "rust-tests.yml::build (x86_64-unknown-linux-gnu)"
BIND_WIN = "rust-tests.yml::piper-plus-python build (windows-latest, 3.13)"
BIND_LINUX = "rust-tests.yml::piper-plus-python build"
CS_WIN = "csharp-ci.yml::build-and-test (windows-latest)"
CS_LINUX = "csharp-ci.yml::build-and-test (ubuntu-24.04)"
GO_WIN = "go-ci.yml::unit-test (windows-latest)"
GO_LINUX = "go-ci.yml::unit-test (ubuntu-24.04)"
G2P_RUST_WIN = "g2p-rust-ci.yml::test (windows-latest, stable)"
G2P_RUST_LINUX = "g2p-rust-ci.yml::test (ubuntu-24.04, stable)"
JA_WIN = "test-japanese-tts.yml::Build and test Japanese TTS (windows-latest) / Build on windows-latest"
JA_LINUX = "test-japanese-tts.yml::Build and test Japanese TTS (ubuntu-latest) / Build on ubuntu-latest"
CPP_WIN = "ci.yml::cpp-tests / C++ Debug on windows-2022"
SCRIPTS_WIN = "scripts-tests.yml::tests/scripts (windows-latest)"

CASES = {
    # A Windows input runs the Windows entry.
    "python-windows-branch": {
        "files": ["src/python/piper_train/_compat.py"],
        "runs": {PY_WIN, PY_LINUX},
        "skips": set(),
        "dev": set(),
    },
    "python-lock": {
        "files": ["uv.lock"],
        "runs": {PY_WIN},
        "skips": set(),
        "dev": set(),
    },
    "rust-windows-branch": {
        "files": ["src/rust/piper-core/src/dictionary_manager.rs"],
        "runs": {RUST_WIN, BIND_WIN},
        "skips": set(),
        "dev": set(),
    },
    "rust-windows-test": {
        # A test file: the wheel build does not compile it.
        "files": ["src/rust/piper-core/tests/test_embedding_dimensions.rs"],
        "runs": {RUST_WIN},
        "skips": {BIND_WIN},
        "dev": {BIND_WIN},
    },
    "cargo-lock": {
        "files": ["src/rust/Cargo.lock"],
        "runs": {RUST_WIN, BIND_WIN},
        "skips": set(),
        "dev": set(),
    },
    "g2p-crate-manifest": {
        "files": ["src/rust/piper-plus-g2p/Cargo.toml"],
        "runs": {G2P_RUST_WIN, RUST_WIN, BIND_WIN},
        "skips": set(),
        "dev": set(),
    },
    "csharp-windows-branch": {
        "files": ["src/csharp/PiperPlus.Core/Config/DictionaryManager.cs"],
        "runs": {CS_WIN, CS_LINUX},
        "skips": set(),
        "dev": set(),
    },
    "csharp-line-endings": {
        "files": ["src/csharp/PiperPlus.Core/Inference/TimingWriter.cs"],
        "runs": {CS_WIN},
        "skips": set(),
        "dev": set(),
    },
    "csharp-lock": {
        "files": ["src/csharp/PiperPlus.Core/packages.lock.json"],
        "runs": {CS_WIN},
        "skips": set(),
        "dev": set(),
    },
    "go-windows-branch": {
        "files": ["src/go/piperplus/model_manager.go"],
        "runs": {GO_WIN, GO_LINUX},
        "skips": set(),
        "dev": set(),
    },
    "go-module": {
        "files": ["src/go/go.mod"],
        "runs": {GO_WIN},
        "skips": set(),
        "dev": set(),
    },
    "cpp-windows-branch": {
        "files": ["src/cpp/openjtalk_security.c"],
        "runs": {JA_WIN, CPP_WIN},
        "skips": set(),
        "dev": set(),
    },
    "cmake-windows": {
        "files": ["cmake/find_onnxruntime_windows.cmake"],
        "runs": {JA_WIN, CPP_WIN},
        "skips": set(),
        "dev": set(),
    },
    "msvc-action": {
        "files": [".github/actions/setup-msvc/action.yml"],
        "runs": {JA_WIN},
        "skips": set(),
        "dev": set(),
    },
    # Another change runs Linux (and macOS where it applies) on the pull
    # request and Windows on the push to dev.
    "python-source": {
        "files": ["src/python_run/piper_plus/text_splitter.py"],
        "runs": {PY_LINUX},
        "skips": {PY_WIN},
        "dev": {PY_WIN},
    },
    "rust-source": {
        "files": ["src/rust/piper-core/src/lib.rs"],
        # `tests` is skipped as a whole (Ubuntu on CircleCI, no macOS /
        # Windows input); `build` still builds the Linux CLI.
        "runs": {BIND_LINUX, RUST_BUILD_LINUX},
        "skips": {RUST_WIN, BIND_WIN},
        "dev": {RUST_WIN, BIND_WIN},
    },
    "csharp-source": {
        "files": ["src/csharp/PiperPlus.Core/Ssml/SsmlParser.cs"],
        "runs": {CS_LINUX},
        "skips": {CS_WIN},
        "dev": {CS_WIN},
    },
    "go-source": {
        "files": ["src/go/piperplus/voice.go"],
        "runs": {GO_LINUX},
        "skips": {GO_WIN},
        "dev": {GO_WIN},
    },
    "g2p-rust-source": {
        "files": ["src/rust/piper-plus-g2p/src/japanese.rs"],
        "runs": {G2P_RUST_LINUX},
        "skips": {G2P_RUST_WIN, RUST_WIN, BIND_WIN},
        "dev": {G2P_RUST_WIN, RUST_WIN, BIND_WIN},
    },
    "cpp-portable-source": {
        # ci.yml's Windows Debug build runs on every C++ change.
        "files": ["src/cpp/ssml.cpp"],
        "runs": {CPP_WIN, JA_LINUX},
        "skips": {JA_WIN},
        "dev": {JA_WIN},
    },
    "cpp-test-source": {
        # test-japanese-tts.yml does not build the C++ tests.
        "files": ["src/cpp/tests/test_c_api.cpp"],
        "runs": {CPP_WIN},
        "skips": {JA_WIN},
        "dev": {JA_WIN},
    },
    "gate-script": {
        # scripts-tests.yml's Windows job is not reduced.
        "files": ["scripts/check_required_gate.py"],
        "runs": {SCRIPTS_WIN},
        "skips": set(),
        "dev": set(),
    },
    # A change to a workflow alone (most add a path to `paths:`) runs
    # Windows on the push to dev, not on the pull request.
    "python-workflow": {
        "files": [".github/workflows/python-tests.yml"],
        "runs": {PY_LINUX},
        "skips": {PY_WIN},
        "dev": {PY_WIN},
    },
    "rust-workflow": {
        "files": [".github/workflows/rust-tests.yml"],
        "runs": {BIND_LINUX, RUST_BUILD_LINUX},
        "skips": {RUST_WIN, BIND_WIN},
        "dev": {RUST_WIN, BIND_WIN},
    },
    "csharp-workflow": {
        "files": [".github/workflows/csharp-ci.yml"],
        "runs": {CS_LINUX},
        "skips": {CS_WIN},
        "dev": {CS_WIN},
    },
    "go-workflow": {
        "files": [".github/workflows/go-ci.yml"],
        "runs": {GO_LINUX},
        "skips": {GO_WIN},
        "dev": {GO_WIN},
    },
    "g2p-rust-workflow": {
        "files": [".github/workflows/g2p-rust-ci.yml"],
        "runs": {G2P_RUST_LINUX},
        "skips": {G2P_RUST_WIN},
        "dev": {G2P_RUST_WIN},
    },
    "japanese-tts-workflow": {
        "files": [".github/workflows/test-japanese-tts.yml"],
        "runs": {JA_LINUX},
        "skips": {JA_WIN},
        "dev": {JA_WIN},
    },
}


@functools.cache
def _cached_keys(event: str, files: tuple[str, ...] | None) -> frozenset[str]:
    # With the CircleCI PR offload off: an offloaded Linux job (the Ubuntu
    # entries of Go / Rust / G2P Rust) still starts for the pull request, on
    # CircleCI instead of Actions (.circleci/offload.toml,
    # docs/ci/circleci-pilot.md).
    jobs, warnings = ci_job_matrix.expand(
        event,
        files=None if files is None else list(files),
        vars={"CIRCLECI_PR_OFFLOAD": "false"},
    )
    assert not warnings, warnings
    return frozenset(j.key for j in jobs)


def _keys(event: str, files: list[str] | None) -> set[str]:
    return set(_cached_keys(event, None if files is None else tuple(files)))


@pytest.mark.parametrize("case", sorted(CASES))
def test_cases_name_real_files_and_jobs(case: str) -> None:
    """A misspelt job key would make the `skips` check pass on nothing."""
    spec = CASES[case]
    missing = [f for f in spec["files"] if not (ROOT / f).exists()]
    assert missing == [], "a case names a file that no longer exists"
    every = _keys("pull_request", None) | _keys("push", None)
    assert (spec["runs"] | spec["skips"]) - every == set(), "no such job"


@pytest.mark.parametrize("case", sorted(CASES))
def test_pull_request_starts_the_windows_jobs_its_changes_need(case: str) -> None:
    spec = CASES[case]
    started = _keys("pull_request", spec["files"])
    assert spec["runs"] - started == set(), "expected on the pull request"
    assert spec["skips"] & started == set(), "not expected on the pull request"


@pytest.mark.parametrize("case", sorted(CASES))
def test_push_to_dev_starts_what_the_pull_request_skipped(case: str) -> None:
    spec = CASES[case]
    assert spec["dev"] <= spec["skips"]
    assert spec["dev"] - _keys("push", spec["files"]) == set()


def test_push_to_dev_starts_every_reduced_windows_job() -> None:
    on_push = _keys("push", None)
    reduced = {PY_WIN, RUST_WIN, BIND_WIN, CS_WIN, GO_WIN, G2P_RUST_WIN, JA_WIN}
    assert reduced - on_push == set()


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text("utf-8"))


def _filters(workflow: str, job: str = "changes") -> dict[str, list[str]]:
    for step in _workflow(workflow)["jobs"][job]["steps"]:
        if "dorny/paths-filter" in str(step.get("uses", "")):
            return yaml.safe_load(step["with"]["filters"])
    raise AssertionError(f"{workflow}:{job} has no dorny/paths-filter step")


@functools.cache
def _tracked() -> tuple[str, ...]:
    return tuple(
        subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    )


# (workflow, filter) of each filter that decides whether a pull request runs
# a Windows job.
WINDOWS_FILTERS = [
    ("python-tests.yml", "windows"),
    ("rust-tests.yml", "windows"),
    ("rust-tests.yml", "windows-bindings"),
    ("csharp-ci.yml", "windows"),
    ("go-ci.yml", "windows"),
    ("g2p-rust-ci.yml", "windows"),
    ("test-japanese-tts.yml", "windows"),
]


@pytest.mark.parametrize(("workflow", "name"), WINDOWS_FILTERS)
def test_windows_filters_leave_out_the_workflow_files(workflow: str, name: str) -> None:
    """A change to a workflow alone runs Windows on the push to dev.

    Most changes to these workflows add a path to `paths:`; before, each one
    started the Windows jobs on the pull request.
    """
    listed = [p for p in _filters(workflow)[name] if p.startswith(".github/workflows/")]
    assert listed == []


@pytest.mark.parametrize(("workflow", "name"), WINDOWS_FILTERS)
def test_every_windows_filter_pattern_matches_a_tracked_file(workflow: str, name: str) -> None:
    """A renamed input would silently stop starting its check."""
    tracked = list(_tracked())
    stale = [
        p for p in _filters(workflow)[name] if not any(ci_job_matrix.paths_match([p], [f]) for f in tracked)
    ]
    assert stale == [], f"{workflow} filter {name!r} names no tracked file"


@pytest.mark.parametrize(("workflow", "name"), WINDOWS_FILTERS)
def test_windows_filter_files_start_the_workflow(workflow: str, name: str) -> None:
    """A Windows input outside the workflow's own paths would never run the job."""
    trigger = ci_job_matrix._triggers(_workflow(workflow))["pull_request"]
    patterns = _filters(workflow)[name]
    outside = [
        f
        for f in _tracked()
        if ci_job_matrix.paths_match(patterns, [f]) and not ci_job_matrix.path_filter_passes(trigger, [f])
    ]
    assert outside == []


@pytest.mark.parametrize(("workflow", "name"), WINDOWS_FILTERS)
def test_windows_filters_ask_for_no_permission(workflow: str, name: str) -> None:
    """Some of these workflows are `workflow_call` targets; git diffs the base."""
    job = _workflow(workflow)["jobs"]["changes"]
    assert "permissions" not in job
    step = next(s for s in job["steps"] if "dorny/paths-filter" in str(s.get("uses", "")))
    assert step["with"].get("token") == ""
    assert name in job["outputs"]
    # Off a pull request the output reads `true`: a push to dev runs Windows.
    assert job["outputs"][name].startswith("${{ github.event_name != 'pull_request' ||")


# Sources with a Windows branch, and the Windows filter of the workflow that
# tests them. A new branch in another file must be added to the filter, or
# the pull request that adds it runs no Windows job.
_PY_WIN = (
    r"""sys\.platform\s*[!=]=\s*["']win32["']|sys\.platform\.startswith\(["']win"""
    r"""|os\.name\s*[!=]=\s*["']nt["']|[!=]=\s*["']Windows["']"""
)
_RS_WIN = r'cfg!?\((not\()?(windows|unix)\)|target_os\s*=\s*"windows"|target_family\s*=\s*"(windows|unix)"'
_CPP_WIN = r"_WIN32|_WIN64|_MSC_VER"
_CMAKE_WIN = r'\bWIN32\b|\bMSVC\b|\bMINGW\b|CMAKE_SYSTEM_NAME\s+(STREQUAL|MATCHES)\s+"?Windows'
_CPP_BUILT = ["src/cpp/*.c", "src/cpp/*.cpp", "src/cpp/*.h", "src/cpp/*.hpp", "src/cpp/utf8/*.h"]
WINDOWS_BRANCH_SOURCES = [
    # (workflow, filter, file globs, regex, files left out with a reason)
    ("python-tests.yml", "windows", ["src/python/**/*.py", "src/python_run/**/*.py"], _PY_WIN, set()),
    (
        "rust-tests.yml",
        "windows",
        ["src/rust/piper-core/**/*.rs", "src/rust/piper-cli/**/*.rs", "src/rust/piper-python/**/*.rs"],
        _RS_WIN,
        set(),
    ),
    (
        "rust-tests.yml",
        "windows-bindings",
        ["src/rust/piper-core/src/**/*.rs", "src/rust/piper-python/src/**/*.rs"],
        _RS_WIN,
        set(),
    ),
    ("csharp-ci.yml", "windows", ["src/csharp/**/*.cs"], r"OSPlatform\.Windows|IsWindows\(\)|PlatformID\.Win", set()),
    ("go-ci.yml", "windows", ["src/go/**/*.go"], r'GOOS\s*[!=]=\s*"windows"|case\s+"windows"|go:build.*windows', set()),
    ("test-japanese-tts.yml", "windows", _CPP_BUILT, _CPP_WIN, set()),
    ("test-japanese-tts.yml", "windows", ["CMakeLists.txt", "cmake/**/*.cmake"], _CMAKE_WIN, set()),
]


@pytest.mark.parametrize(
    ("workflow", "name", "globs", "pattern", "left_out"),
    WINDOWS_BRANCH_SOURCES,
    ids=[f"{w}:{n}:{','.join(g)}" for w, n, g, _, _ in WINDOWS_BRANCH_SOURCES],
)
def test_sources_with_a_windows_branch_are_windows_inputs(
    workflow: str, name: str, globs: list[str], pattern: str, left_out: set[str]
) -> None:
    regex = re.compile(pattern)
    filt = _filters(workflow)[name]
    branching = [
        f
        for f in _tracked()
        if ci_job_matrix.paths_match(globs, [f]) and regex.search((ROOT / f).read_text("utf-8", errors="replace"))
    ]
    assert branching, "the pattern finds no source; it no longer checks anything"
    missing = sorted(f for f in branching if f not in left_out and not ci_job_matrix.paths_match(filt, [f]))
    assert missing == [], f"{workflow} filter {name!r} misses sources with a Windows branch"
    stale = sorted(f for f in left_out if f not in branching)
    assert stale == [], "a left-out file no longer has a Windows branch"


def test_g2p_crate_has_no_windows_branch() -> None:
    """g2p-rust-ci.yml's `windows` filter lists the crate manifest only."""
    regex = re.compile(_RS_WIN)
    branching = [
        f
        for f in _tracked()
        if ci_job_matrix.paths_match(["src/rust/piper-plus-g2p/**/*.rs"], [f])
        and regex.search((ROOT / f).read_text("utf-8", errors="replace"))
    ]
    assert branching == [], "add these sources to g2p-rust-ci.yml's `windows` filter"


# --- empty matrices --------------------------------------------------------
#
# GitHub fails a run whose job expands to an empty matrix. Leaving out the
# macOS and Windows entries can empty one (rust-tests.yml's `tests`, whose
# Ubuntu entry a same-repository pull request runs on CircleCI), so such a
# job must be skipped by its `if:`.


def _empty_matrix_jobs(files: list[str]) -> list[str]:
    empty = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = yaml.safe_load(path.read_text("utf-8"))
        if not ci_job_matrix.starts_on(doc, "pull_request"):
            continue
        jobs = doc.get("jobs") or {}
        needs = ci_job_matrix._Needs()
        for jid, job in jobs.items():
            outs = ci_job_matrix._paths_filter_outputs(job, files, "pull_request")
            if outs is not None:
                needs[jid] = {"outputs": outs, "result": "success"}
        for jid, job in jobs.items():
            matrix = (job.get("strategy") or {}).get("matrix")
            if matrix is None:
                continue
            ctx = {**ci_job_matrix._context("pull_request", {}), "needs": needs}
            try:
                combos = ci_job_matrix.expand_matrix(matrix, ctx)
                if combos:
                    continue
                if ci_job_matrix.evaluate_if(job.get("if"), ctx):
                    empty.append(f"{path.name}:{jid}")
            except (ci_job_matrix.ExprError, ValueError, TypeError):
                continue
    return empty


@pytest.mark.parametrize(
    "files",
    [[], *[CASES[c]["files"] for c in sorted(CASES)]],
    ids=["nothing", *sorted(CASES)],
)
def test_no_job_runs_with_an_empty_matrix(files: list[str]) -> None:
    assert _empty_matrix_jobs(files) == []


def test_rust_tests_skip_reads_the_offload_condition_of_the_matrix() -> None:
    """`tests` must be left out exactly when its `os` is empty.

    Its `if:` reads `changes.outputs.test`, which repeats the condition under
    which `os` drops Ubuntu (the CircleCI offload) and reads both filters.
    """
    jobs = _workflow("rust-tests.yml")["jobs"]
    assert jobs["test"]["if"] == "needs.changes.outputs.test == 'true'"
    condition = " ".join(str(jobs["changes"]["outputs"]["test"]).split())
    matrix_os = " ".join(str(jobs["test"]["strategy"]["matrix"]["os"]).split())
    for part in (
        "github.event_name == 'pull_request'",
        "github.event.pull_request.base.ref == 'dev'",
        "github.event.pull_request.head.repo.full_name == github.repository",
        "vars.CIRCLECI_PR_OFFLOAD != 'false'",
    ):
        assert part in matrix_os, part
        assert part.replace("github.event_name == 'pull_request'", "github.event_name != 'pull_request'") in condition, part
    assert "steps.filter.outputs.macos == 'true'" in condition
    assert "steps.filter.outputs.windows == 'true'" in condition


@pytest.mark.parametrize(
    ("test_result", "runs"),
    [("success", True), ("skipped", True), ("failure", False), ("cancelled", False)],
)
def test_rust_build_accepts_a_skipped_test_job(test_result: str, runs: bool) -> None:
    job = _workflow("rust-tests.yml")["jobs"]["build"]
    ctx = {
        **ci_job_matrix._context("pull_request", {}),
        "needs": {"clippy": {"result": "success"}, "test": {"result": test_result}},
    }
    assert ci_job_matrix.evaluate_if(job["if"], ctx) is runs
