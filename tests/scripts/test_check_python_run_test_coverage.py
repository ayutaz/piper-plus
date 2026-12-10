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
