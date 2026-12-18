"""Tests for scripts/check_python_test_selection.py."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_python_test_selection.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "python-tests.yml"
CONFTEST = REPO_ROOT / "src" / "python" / "tests" / "conftest.py"


def _module():
    spec = importlib.util.spec_from_file_location("check_python_test_selection", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _expressions():
    return _module().extract_expressions(
        yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    )


def test_reads_the_unix_expressions_of_python_tests_yml():
    assert _expressions() == [
        "unit and not training and not benchmark and not inference",
        "integration and not benchmark",
        "inference and unit",
        "training and unit",
        "benchmark",
    ]


def test_windows_step_is_not_counted():
    """The Windows step runs a subset; counting it would hide a
    test that only Windows selects but Unix never runs."""
    workflow = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "if": "runner.os == 'Windows'",
                        "run": 'cd src/python\npytest tests/ -m "unit"\n',
                    },
                    {"run": 'cd src/python_run\npytest tests/ -m "unit"\n'},
                    {"run": 'cd src/python\npytest tests/ -v -m "integration"\n'},
                ]
            }
        }
    }
    assert _module().extract_expressions(workflow) == ["integration"]


def test_selection_reads_only_real_pytest_argv_and_preserves_exclusions():
    workflow = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "run": (
                            "echo \"pytest tests/ -m 'fake'\"\n"
                            'echo -m pytest tests/ -m "fake-wrapper"\n'
                            'uv run printf pytest tests/ -m "fake-uv"\n'
                            '# pytest tests/ -m "comment"\n'
                            "cd src/python\n"
                            'pytest tests/ -m "unit" --ignore=tests/test_skip.py '
                            '--deselect tests/test_drop.py::test_one -k "not slow"\n'
                        )
                    },
                    {
                        "continue-on-error": True,
                        "run": 'cd src/python\npytest tests/ -m "not-counted"\n',
                    },
                ]
            }
        }
    }

    assert _module().extract_invocations(workflow) == [
        (
            "unit",
            (
                "--ignore=tests/test_skip.py",
                "--deselect",
                "tests/test_drop.py::test_one",
                "-k",
                "not slow",
            ),
        )
    ]


def test_coalesce_invocations_reduces_collections_without_merging_exclusions():
    invocations = [
        ("unit", ()),
        ("integration", ()),
        ("benchmark", ()),
        ("unit", ("--ignore=tests/test_skip.py",)),
    ]

    assert _module().coalesce_invocations(invocations) == [
        ("(unit) or (integration) or (benchmark)", ()),
        ("unit", ("--ignore=tests/test_skip.py",)),
    ]


def test_coalesce_invocations_preserves_empty_marker_expression():
    assert _module().coalesce_invocations(
        [("", ()), ("unit", ()), (" ", ())]
    ) == [("", ()), (" ", ()), ("unit", ())]


def test_coalesce_invocations_rejects_malformed_expression_before_wrapping():
    with pytest.raises(SystemExit, match="invalid marker expression"):
        _module().coalesce_invocations([("unit) or (integration", ())])


def test_windows_installs_training_deps_for_compile_resume_order():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = data["jobs"]["test"]["steps"]
    install = next(
        step["run"]
        for step in steps
        if step.get("name") == "Install Python dependencies (Windows)"
    )
    assert "torch==2.11.0" in install
    assert "torchaudio==2.11.0" in install
    assert "pytorch-lightning" in install
    assert "torchmetrics" in install
    assert "tensorboard" in install
    assert "librosa" in install
    assert "--only-binary=:all:" in install
    assert "https://download.pytorch.org/whl/cpu" in install
    assert "numba>=0.61.0" in install

    test_step = next(
        step["run"]
        for step in steps
        if step.get("name") == "Run unit tests (Windows)"
    )
    assert "--ignore=tests/test_compile_resume_order.py" not in test_step
    # The dataset cache-header tests import torch and must run on Windows.
    assert "--ignore=tests/test_dataset_max_spec_length.py" not in test_step


def test_reports_a_test_no_expression_selects():
    full = {"a::t1", "a::t2", "b::t3"}
    assert _module().unselected(full, [{"a::t1"}, {"b::t3"}]) == ["a::t2"]
    assert _module().unselected(full, [{"a::t1", "a::t2"}, {"b::t3"}]) == []


def test_conftest_markers_match_what_the_expressions_build_on():
    """The selectable markers in conftest.py are exactly the ones the CI
    expressions select by; adding a marker on one side only reopens the gap."""
    text = CONFTEST.read_text(encoding="utf-8")
    assert (
        'SELECTABLE_MARKERS = frozenset({"unit", "integration", "benchmark"})' in text
    )
    assert "@pytest.hookimpl(tryfirst=True)" in text
    positive = set()
    for expr in _expressions():
        for clause in expr.split(" and "):
            if not clause.startswith("not "):
                positive.add(clause.strip())
    assert positive - {"training", "inference"} == {"unit", "integration", "benchmark"}


def _skip_gate_run() -> str:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return next(
        step["run"]
        for step in workflow["jobs"]["test"]["steps"]
        if step.get("name") == "Fail on tests skipped without an allowlist entry"
    )


def _bash_executable() -> str:
    """Use Git for Windows Bash, never the WSL launcher."""
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash and Path(bash).is_file(), "Bash is required for this test"
        return bash
    candidates = []
    for variable in ("ProgramW6432", "PROGRAMFILES", "ProgramFiles"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "Git" / "bin" / "bash.exe")
    git = shutil.which("git.exe") or shutil.which("git")
    if git:
        candidates.append(Path(git).resolve().parent.parent / "bin" / "bash.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise AssertionError("Git for Windows Bash is required; refusing WSL bash")


def _execute_skip_gate(tmp_path: Path, *, runner_os: str, python_version: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    capture = tmp_path / "python-argv.txt"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(parents=True)
    fake_python = fake_bin / "python"
    fake_python.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$@" > "$PIPER_CAPTURE"\n',
        encoding="utf-8",
        newline="\n",
    )
    fake_python.chmod(0o755)
    command = _skip_gate_run().replace("${{ matrix.python-version }}", python_version)
    environment = os.environ.copy()
    environment.update(
        {
            "PIPER_CAPTURE": "python-argv.txt",
            "PIPER_PLUS_SKIP_LOG": "pytest-skips.jsonl",
            "RUNNER_OS": runner_os,
        }
    )
    shell_script = 'export PATH="$PWD/bin:$PATH"\n' + command
    result = subprocess.run(
        # GitHub's `shell: bash` wrapper supplies -e -o pipefail, not -u.
        # The Windows lane intentionally expands an empty args array.
        [_bash_executable(), "-eo", "pipefail", "-c", shell_script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, capture.read_text(encoding="utf-8").splitlines()


def test_bash_selection_returns_a_real_executable():
    bash = _bash_executable()
    assert Path(bash).is_file()
    if os.name == "nt":
        assert Path(bash).name.lower() == "bash.exe"
        assert Path(bash).parent.name.lower() == "bin"


def test_skip_gate_expands_matrix_condition_and_bash_array(tmp_path):
    linux, linux_args = _execute_skip_gate(
        tmp_path / "linux", runner_os="Linux", python_version="3.11"
    )
    assert linux.returncode == 0, linux.stderr
    assert linux_args[:4] == [
        "scripts/check_test_skips.py",
        "check",
        "--runtime",
        "python",
    ]
    assert "--forbid-skip" in linux_args
    assert "${args[@]}" not in linux_args
    assert linux_args[-1].endswith("pytest-skips.jsonl")

    windows, windows_args = _execute_skip_gate(
        tmp_path / "windows", runner_os="Windows", python_version="3.12"
    )
    assert windows.returncode == 0, windows.stderr
    assert "--forbid-skip" not in windows_args
    assert windows_args[-1].endswith("pytest-skips.jsonl")


def test_ignore_glob_is_passed_to_the_collection():
    workflow = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "run": (
                            "cd src/python\n"
                            'pytest tests/ -m "unit" --ignore-glob=tests/test_a*.py '
                            "--ignore-glob 'tests/test_b*.py'\n"
                        )
                    }
                ]
            }
        }
    }

    assert _module().extract_invocations(workflow) == [
        (
            "unit",
            (
                "--ignore-glob=tests/test_a*.py",
                "--ignore-glob",
                "tests/test_b*.py",
            ),
        )
    ]


def test_steps_and_jobs_that_never_run_are_not_counted():
    run = 'cd src/python\npytest tests/ -m "{}"\n'
    workflow = {
        "jobs": {
            "test": {
                "steps": [
                    {"if": False, "run": run.format("bool-false")},
                    {"if": "false", "run": run.format("string-false")},
                    {"if": "${{ false }}", "run": run.format("expr-false")},
                    {"if": "${{false}}", "run": run.format("expr-false-tight")},
                    {"if": "runner.os != 'Windows'", "run": run.format("unit")},
                ]
            },
            "disabled": {
                "if": "${{ false }}",
                "steps": [{"run": run.format("disabled-job")}],
            },
        }
    }

    assert _module().extract_expressions(workflow) == ["unit"]
