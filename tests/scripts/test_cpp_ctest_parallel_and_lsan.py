"""ctest parallelism and the LeakSanitizer options of _build-test-cpp.yml.

The "Run tests" step used to run ctest serially on Linux and macOS (842 s on
the Linux Debug entry) and with ``--parallel 2`` on Windows. It now runs one
test per core, and two under AddressSanitizer, whose processes take much more
memory.

Under asan the step exports LSAN_OPTIONS for src/cpp/tests/lsan_suppressions.txt
(ONNX Runtime's process-lifetime allocations), with an absolute path, because
the ctest entries run from different working directories, and with
``print_suppressions=0``, because otherwise every suppressed process prints a
"Suppressions used:" table on stderr and the CLI tests that count stderr lines
fail.

These tests run the step's own script with fake ``ctest`` and ``nproc``
executables, so they check what ctest is given and that LSAN_OPTIONS reaches a
child process, not only the text of the workflow.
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
WORKFLOW = ROOT / ".github" / "workflows" / "_build-test-cpp.yml"
SUPPRESSIONS = ROOT / "src" / "cpp" / "tests" / "lsan_suppressions.txt"
FAKE_CORES = 4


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


def _posix(path: Path) -> str:
    text = path.as_posix()
    if os.name == "nt" and re.match(r"^[A-Za-z]:/", text):
        return "/" + text[0].lower() + text[2:]
    return text


def _run_tests_step() -> dict:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = doc["jobs"]["build-and-test"]["steps"]
    matches = [s for s in steps if s.get("name") == "Run tests"]
    assert len(matches) == 1, "_build-test-cpp.yml must have one 'Run tests' step"
    return matches[0]


def _script(runner_os: str, integration: bool) -> str:
    step = _run_tests_step()
    values = {
        "runner.os": runner_os,
        "matrix.build-type": "Debug",
        "inputs.run-integration-tests": "true" if integration else "false",
    }

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        assert key in values, f"unexpected expression in Run tests: {key}"
        return values[key]

    script = re.sub(r"\$\{\{\s*([\w.-]+)\s*\}\}", replace, step["run"])
    assert "${{" not in script
    return script


def _run(
    tmp_path: Path,
    sanitizer: str,
    *,
    runner_os: str = "Linux",
    integration: bool = False,
    workspace: Path = ROOT,
) -> tuple[subprocess.CompletedProcess[str], list[list[str]], str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "ctest-calls.log"
    fake_ctest = bin_dir / "ctest"
    # One line per call: the LSAN_OPTIONS the child sees, then its arguments.
    fake_ctest.write_text(
        "#!/usr/bin/env bash\n"
        f'{{ printf "LSAN=%s" "${{LSAN_OPTIONS-<unset>}}"; printf "\\t%s" "$@"; printf "\\n"; }} >> "{_posix(calls)}"\n'
        "exit 0\n",
        encoding="utf-8",
        newline="\n",
    )
    fake_nproc = bin_dir / "nproc"
    fake_nproc.write_text(
        f"#!/usr/bin/env bash\necho {FAKE_CORES}\n", encoding="utf-8", newline="\n"
    )
    for fake in (fake_ctest, fake_nproc):
        fake.chmod(0o755)
    work = tmp_path / "work"
    (work / "build").mkdir(parents=True)
    github_env = tmp_path / "github_env"
    github_env.write_text("", encoding="utf-8")
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()

    env = dict(os.environ)
    env.pop("LSAN_OPTIONS", None)
    env.update(
        {
            "SANITIZER": sanitizer,
            "GITHUB_WORKSPACE": workspace.as_posix(),
            "GITHUB_ENV": github_env.as_posix(),
            "RUNNER_TEMP": runner_temp.as_posix(),
        }
    )
    prelude = f'export PATH="{_posix(bin_dir)}:$PATH"\nset -eo pipefail\n'
    result = subprocess.run(
        [_bash(), "-c", prelude + _script(runner_os, integration)],
        cwd=work,
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return (
        result,
        [line.split("\t") for line in lines],
        github_env.read_text(encoding="utf-8"),
    )


def _test_runs(calls: list[list[str]]) -> list[list[str]]:
    # The listing call (ctest -C Debug -N) runs no test.
    return [c for c in calls if "-N" not in c[1:]]


def _parallel(call: list[str]) -> str:
    args = call[1:]
    assert args.count("--parallel") == 1, f"ctest must get one --parallel: {args}"
    return args[args.index("--parallel") + 1]


def _expected_lsan(workspace: Path = ROOT) -> str:
    return f"suppressions={workspace.as_posix()}/src/cpp/tests/lsan_suppressions.txt:print_suppressions=0"


def test_run_tests_step_reads_the_sanitizer_from_env():
    # The runs below set SANITIZER the way this env entry does on the runner.
    assert (
        _run_tests_step().get("env", {}).get("SANITIZER") == "${{ inputs.sanitizer }}"
    )


@pytest.mark.parametrize("runner_os", ["Linux", "macOS", "Windows"])
@pytest.mark.parametrize("integration", [True, False])
def test_ctest_runs_one_test_per_core_without_a_sanitizer(
    tmp_path, runner_os, integration
):
    result, calls, github_env = _run(
        tmp_path, "none", runner_os=runner_os, integration=integration
    )
    assert result.returncode == 0, result.stdout + result.stderr
    runs = _test_runs(calls)
    assert len(runs) == 1, calls
    assert _parallel(runs[0]) == str(FAKE_CORES)
    assert runs[0][0] == "LSAN=<unset>"
    assert "LSAN_OPTIONS" not in github_env


def test_ubsan_keeps_one_test_per_core(tmp_path):
    # UBSan adds little memory per process; only ASan is held to 2.
    result, calls, github_env = _run(tmp_path, "ubsan")
    assert result.returncode == 0, result.stdout + result.stderr
    (run,) = _test_runs(calls)
    assert _parallel(run) == str(FAKE_CORES)
    assert run[0] == "LSAN=<unset>"
    assert "LSAN_OPTIONS" not in github_env


@pytest.mark.parametrize("sanitizer", ["asan", "asan-ubsan"])
def test_asan_runs_two_tests_and_children_inherit_the_suppressions(tmp_path, sanitizer):
    result, calls, github_env = _run(tmp_path, sanitizer)
    assert result.returncode == 0, result.stdout + result.stderr
    (run,) = _test_runs(calls)
    assert _parallel(run) == "2"
    expected = _expected_lsan()
    # ctest is a child of the step's shell, as the CLI under test is a child
    # of the gtest binary (popen) or of cmake -P (execute_process).
    assert run[0] == f"LSAN={expected}"
    assert f"LSAN_OPTIONS={expected}" in github_env.splitlines(), (
        "the C API examples smoke after Run tests also runs asan binaries"
    )


def test_asan_suppression_path_is_absolute_and_silent(tmp_path):
    result, calls, _ = _run(tmp_path, "asan")
    assert result.returncode == 0, result.stdout + result.stderr
    (run,) = _test_runs(calls)
    options = run[0].removeprefix("LSAN=")
    assert options.endswith(":print_suppressions=0"), options
    path = options.removeprefix("suppressions=").removesuffix(":print_suppressions=0")
    # GITHUB_WORKSPACE is absolute on the runner; the option must not be a
    # path relative to whatever directory a ctest entry runs in.
    assert Path(path).is_absolute(), path
    assert Path(path) == SUPPRESSIONS


def test_asan_fails_fast_without_the_suppressions_file(tmp_path):
    empty = tmp_path / "empty-workspace"
    empty.mkdir()
    result, calls, _ = _run(tmp_path, "asan", workspace=empty)
    assert result.returncode != 0
    assert "lsan_suppressions.txt is missing or empty" in result.stdout + result.stderr
    assert _test_runs(calls) == []


def test_suppressions_file_holds_the_onnx_runtime_rule_only():
    rules = [
        line.strip()
        for line in SUPPRESSIONS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    # tests/asan_lsan_suppressions.txt (Kotlin G2P) also suppresses
    # openjtalk_create, which would match the C++ runtime's own statically
    # linked wrapper and hide real leaks.
    assert rules == ["leak:libonnxruntime.so"]
    assert "asan_lsan_suppressions" not in _run_tests_step()["run"]
