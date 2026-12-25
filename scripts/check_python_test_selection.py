#!/usr/bin/env python3
"""Check that python-tests.yml selects every test in src/python/tests.

python-tests.yml runs ``src/python/tests`` only through ``pytest -m <expr>``
steps. A test outside every expression is collected and deselected by all of
them, so it never runs: 274 tests (25 files) were in that state, including
the Super-MAS dispatch guard and a speaker-encoder golden check that had been
failing unseen (#857).

This script reads the ``-m`` expressions of the Unix steps that run
``pytest tests/`` from ``src/python``, groups compatible expressions, asks
pytest itself to collect each group (``--collect-only``), and fails if their
union is not the full collection.
Each group keeps the step's exclusion options (``-k``, ``--deselect``,
``--ignore``, ``--ignore-glob``) so the collection matches what CI runs.
Jobs and steps whose ``if:`` is a literal false (``false``, ``"false"``,
``${{ false }}``) never run and are not counted; the step for
``runner.os == 'Windows'`` runs a subset and is not counted either.
``src/python/tests/conftest.py`` makes the full collection fail for a test
with no ``unit`` / ``integration`` / ``benchmark`` marker, which this script
reports as a failure too.

Usage (from the repository root, in an environment with the train extras)::

    python scripts/check_python_test_selection.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


try:
    from scripts.pytest_workflow import exclusion_args, never_runs, pytest_argv
except ModuleNotFoundError:  # Executed directly as ``python scripts/check_*.py``.
    from pytest_workflow import exclusion_args, never_runs, pytest_argv

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "python-tests.yml"
TEST_ROOT = REPO_ROOT / "src" / "python"


def extract_invocations(workflow: dict) -> list[tuple[str, tuple[str, ...]]]:
    """Return marker expressions and exclusion args of real pytest steps."""
    invocations: list[tuple[str, tuple[str, ...]]] = []
    # python-tests.yml's macOS / Windows job shares the Ubuntu job's steps by
    # YAML anchor; the loader returns the same list, read once.
    seen_steps: list[list] = []
    for job in workflow.get("jobs", {}).values():
        if never_runs(job.get("if")):
            continue
        steps = job.get("steps", [])
        if any(steps is s for s in seen_steps):
            continue
        seen_steps.append(steps)
        job_continue = job.get("continue-on-error") not in (None, False, "false")
        for step in steps:
            run = step.get("run") or ""
            if "cd src/python\n" not in run:
                continue
            if never_runs(step.get("if")):
                continue
            if "runner.os == 'Windows'" in str(step.get("if", "")):
                continue
            step_continue = step.get("continue-on-error") not in (None, False, "false")
            if job_continue or step_continue:
                continue
            for argv in pytest_argv(run):
                if "tests/" not in argv and "tests" not in argv:
                    continue
                for index, token in enumerate(argv[:-1]):
                    if token in {"-m", "--markexpr"}:
                        invocations.append((argv[index + 1], exclusion_args(argv)))
                        break
    return invocations


def extract_expressions(workflow: dict) -> list[str]:
    """``-m`` expressions of the non-Windows steps that run src/python/tests."""
    return [expression for expression, _ in extract_invocations(workflow)]


def coalesce_invocations(
    invocations: list[tuple[str, tuple[str, ...]]],
) -> list[tuple[str, tuple[str, ...]]]:
    """Combine marker expressions that use the same pytest exclusions.

    A single pytest collection with ``(expr1) or (expr2)`` has the same
    selected test set as collecting each expression separately and taking the
    union. Keep invocations with different exclusion arguments separate so
    their selection semantics remain unchanged.
    """
    try:
        from _pytest.mark.expression import Expression
    except ImportError:
        # pytest is required by collect(), but keep the helper safe for
        # callers that only inspect workflow parsing without pytest installed.
        return invocations

    grouped: dict[tuple[str, ...], list[str]] = {}
    for expression, exclusions in invocations:
        if expression.strip():
            try:
                Expression.compile(expression)
            except SyntaxError as error:
                raise SystemExit(
                    f"invalid marker expression {expression!r}: {error}"
                ) from error
        expressions = grouped.setdefault(exclusions, [])
        if expression not in expressions:
            expressions.append(expression)

    combined: list[tuple[str, tuple[str, ...]]] = []
    for exclusions, expressions in grouped.items():
        # Empty and whitespace-only marker expressions have distinct pytest
        # semantics. Keep each raw form separate instead of wrapping it.
        blank = [expression for expression in expressions if not expression.strip()]
        nonblank = [expression for expression in expressions if expression.strip()]
        combined.extend((expression, exclusions) for expression in blank)
        if nonblank:
            expression = (
                nonblank[0]
                if len(nonblank) == 1
                else " or ".join(f"({item})" for item in nonblank)
            )
            combined.append((expression, exclusions))
    return combined


def collect(
    expression: str | None,
    python: str = sys.executable,
    extra_args: tuple[str, ...] = (),
) -> set[str]:
    cmd = [
        python,
        "-m",
        "pytest",
        "tests/",
        "--collect-only",
        "-q",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
    ]
    if expression is not None:
        cmd += ["-m", expression]
    cmd += list(extra_args)
    proc = subprocess.run(
        cmd, cwd=TEST_ROOT, capture_output=True, text=True, check=False
    )
    # 5 = nothing collected, which is a valid (empty) selection.
    if proc.returncode not in (0, 5):
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise SystemExit(f"collection failed ({proc.returncode}): {' '.join(cmd)}")
    return {line.strip() for line in proc.stdout.splitlines() if "::" in line}


def unselected(full: set[str], selections: list[set[str]]) -> list[str]:
    chosen: set[str] = set().union(*selections) if selections else set()
    return sorted(full - chosen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflow", type=Path, default=WORKFLOW)
    args = parser.parse_args(argv)

    invocations = extract_invocations(
        yaml.safe_load(args.workflow.read_text(encoding="utf-8"))
    )
    if not invocations:
        print(f"no `pytest tests/ -m` steps found in {args.workflow}", file=sys.stderr)
        return 1
    full = collect(None)
    selections = []
    for expr, exclusions in coalesce_invocations(invocations):
        chosen = collect(expr, extra_args=exclusions)
        print(f"{len(chosen):5d}  -m {expr!r}")
        selections.append(chosen)
    missing = unselected(full, selections)
    print(f"{len(full):5d}  collected")
    if missing:
        print(f"{len(missing)} tests are selected by no CI step:", file=sys.stderr)
        for nodeid in missing:
            print(f"  {nodeid}", file=sys.stderr)
        return 1
    print("every collected test is selected by at least one CI step")
    return 0


if __name__ == "__main__":
    sys.exit(main())
