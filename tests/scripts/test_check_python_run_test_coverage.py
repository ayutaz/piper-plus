"""Regression tests for explicit pytest file coverage parsing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_python_run_test_coverage.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "check_python_run_test_coverage", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_positive_paths_ignore_comments_echo_and_exclusion_values():
    mod = _module()
    document = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "run": (
                            "# pytest tests/test_comment.py\n"
                            'echo "pytest tests/test_echo.py"\n'
                            "cd src/python_run\n"
                            "python -m pytest tests/test_real.py "
                            "--ignore=tests/test_ignored.py "
                            "--deselect tests/test_deselected.py::test_case "
                            '-k "not test_keyword.py"\n'
                        )
                    }
                ]
            }
        }
    }

    invocations = list(mod.iter_workflow_pytest(document))

    assert len(invocations) == 1
    assert mod.positive_test_paths(
        invocations[0].argv, invocations[0].working_directory
    ) == {"test_real.py"}
    assert not invocations[0].continue_on_error


def test_positive_paths_accept_uv_and_multiline_pytest_commands():
    mod = _module()
    document = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "run": (
                            "cd src/python_run\n"
                            "uv run pytest \\\n+                            tests/test_one.py \\\n+                            tests/test_two.py\n"
                        )
                    }
                ]
            }
        }
    }

    invocations = list(mod.iter_workflow_pytest(document))

    assert len(invocations) == 1
    assert mod.positive_test_paths(
        invocations[0].argv, invocations[0].working_directory
    ) == {"test_one.py", "test_two.py"}


def test_continue_on_error_job_is_not_counted():
    mod = _module()
    document = {
        "jobs": {
            "test": {
                "continue-on-error": True,
                "steps": [{"run": "pytest tests/test_not_a_gate.py"}],
            }
        }
    }

    invocations = list(mod.iter_workflow_pytest(document))

    assert len(invocations) == 1
    assert invocations[0].continue_on_error


def test_repo_root_test_with_same_basename_is_not_runtime_coverage():
    mod = _module()
    document = {
        "jobs": {"test": {"steps": [{"run": "pytest tests/test_runtime.py"}]}}
    }

    invocation = next(mod.iter_workflow_pytest(document))

    assert mod.positive_test_paths(invocation.argv, invocation.working_directory) == set()


def test_keyword_exclusion_can_remove_an_explicit_runtime_file():
    mod = _module()
    document = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "run": (
                            "cd src/python_run\n"
                            'pytest tests/test_runtime.py -k "not test_runtime"\n'
                        )
                    }
                ]
            }
        }
    }

    invocation = next(mod.iter_workflow_pytest(document))

    assert mod.positive_test_paths(invocation.argv, invocation.working_directory) == set()


def test_ignore_exclusion_removes_an_explicit_runtime_file():
    mod = _module()
    document = {
        "jobs": {
            "test": {
                "steps": [
                    {
                        "run": (
                            "cd src/python_run\n"
                            "pytest tests/test_runtime.py "
                            "--ignore tests/test_runtime.py\n"
                        )
                    }
                ]
            }
        }
    }

    invocation = next(mod.iter_workflow_pytest(document))

    assert mod.positive_test_paths(invocation.argv, invocation.working_directory) == set()


def _referenced(mod, document) -> set[str]:
    """The files the gate would count for one workflow document."""
    referenced: set[str] = set()
    for invocation in mod.iter_workflow_pytest(document):
        if not invocation.continue_on_error:
            referenced |= mod.positive_test_paths(
                invocation.argv, invocation.working_directory
            )
    return referenced


def _step(command: str, **extra) -> dict:
    return {"jobs": {"test": {"steps": [{"run": command, **extra}]}}}


# --- (1) whole-file --deselect ---------------------------------------------


def test_whole_file_deselect_removes_the_runtime_file():
    mod = _module()
    for option in (
        "--deselect tests/test_runtime.py",
        "--deselect=tests/test_runtime.py",
        "--deselect tests/test_runtime.py::",
    ):
        document = _step(
            "cd src/python_run\n"
            f"pytest tests/test_runtime.py tests/test_kept.py {option}\n"
        )
        assert _referenced(mod, document) == {"test_kept.py"}, option


def test_whole_file_deselect_from_repo_root_removes_the_runtime_file():
    mod = _module()
    document = _step(
        "pytest src/python_run/tests/test_runtime.py "
        "--deselect src/python_run/tests/test_runtime.py\n"
    )
    assert _referenced(mod, document) == set()


def test_single_test_deselect_keeps_the_runtime_file():
    mod = _module()
    document = _step(
        "cd src/python_run\n"
        "pytest tests/test_runtime.py "
        "--deselect tests/test_runtime.py::test_one "
        "--deselect=tests/test_runtime.py::TestCase::test_two\n"
    )
    assert _referenced(mod, document) == {"test_runtime.py"}


# --- (2) -k that selects nothing from the file -----------------------------


def test_keyword_that_matches_nothing_removes_the_runtime_file():
    mod = _module()
    for keyword in ("zzz", "--keyword=zzz", "test_other", "test_runtime and zzz"):
        option = keyword if keyword.startswith("--") else f'-k "{keyword}"'
        document = _step(
            f"cd src/python_run\npytest tests/test_runtime.py {option}\n"
        )
        assert _referenced(mod, document) == set(), keyword


def test_keyword_that_narrows_inside_the_file_keeps_it():
    mod = _module()
    for keyword in ("not slow", "TEST_RUNTIME", "runtime or zzz", ""):
        document = _step(
            f'cd src/python_run\npytest tests/test_runtime.py -k "{keyword}"\n'
        )
        assert _referenced(mod, document) == {"test_runtime.py"}, keyword


def test_keyword_exclusion_by_partial_file_name_removes_it():
    mod = _module()
    document = _step(
        "cd src/python_run\n"
        'pytest tests/test_runtime.py tests/test_kept.py -k "not runtime"\n'
    )
    assert _referenced(mod, document) == {"test_kept.py"}


def test_malformed_keyword_expression_is_not_counted():
    mod = _module()
    document = _step('cd src/python_run\npytest tests/test_runtime.py -k "(a"\n')
    assert _referenced(mod, document) == set()


# --- (3) --ignore-glob -------------------------------------------------------


def test_ignore_glob_removes_matching_runtime_files():
    mod = _module()
    for option in (
        "--ignore-glob=*runtime*",
        "--ignore-glob '*runtime.py'",
        "--ignore-glob=tests/test_run*.py",
    ):
        document = _step(
            "cd src/python_run\n"
            f"pytest tests/test_runtime.py tests/test_kept.py {option}\n"
        )
        assert _referenced(mod, document) == {"test_kept.py"}, option


def test_ignore_glob_from_repo_root_uses_the_repo_relative_path():
    mod = _module()
    document = _step(
        "pytest src/python_run/tests/test_runtime.py "
        "--ignore-glob=src/python_run/tests/*\n"
    )
    assert _referenced(mod, document) == set()


def test_ignore_glob_value_is_not_a_positive_path():
    mod = _module()
    document = _step(
        "cd src/python_run\n"
        "pytest tests/test_kept.py --ignore-glob tests/test_runtime.py\n"
    )
    assert _referenced(mod, document) == {"test_kept.py"}


# --- (4) if: false ---------------------------------------------------------


def test_step_that_never_runs_is_not_counted():
    mod = _module()
    command = "cd src/python_run\npytest tests/test_runtime.py\n"
    for condition in (False, "false", " FALSE ", "${{ false }}", "${{false}}"):
        document = _step(command, **{"if": condition})
        assert _referenced(mod, document) == set(), condition


def test_job_that_never_runs_is_not_counted():
    mod = _module()
    for condition in (False, "false", "${{  false  }}"):
        document = {
            "jobs": {
                "test": {
                    "if": condition,
                    "steps": [
                        {"run": "cd src/python_run\npytest tests/test_runtime.py\n"}
                    ],
                }
            }
        }
        assert _referenced(mod, document) == set(), condition


def test_runtime_conditions_are_still_counted():
    mod = _module()
    command = "cd src/python_run\npytest tests/test_runtime.py\n"
    for condition in (True, "runner.os != 'Windows'", "${{ !cancelled() }}", "falsey"):
        document = _step(command, **{"if": condition})
        assert _referenced(mod, document) == {"test_runtime.py"}, condition
