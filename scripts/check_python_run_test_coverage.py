#!/usr/bin/env python3
"""Every src/python_run test file must be referenced by a CI workflow.

`.github/workflows/python-tests.yml` invokes pytest with an EXPLICIT file list
rather than a directory, so a newly added test file runs locally but never in
CI -- it is simply absent from the command line. Seven files had accumulated
in that state (131 tests that had never executed in CI) before this gate
existed.

That is the same failure shape as issues #652 and #659: the gate stays green
because its subject is not part of what the gate looks at. This script closes
it by requiring that every `src/python_run/tests/test_*.py` is named by at
least one workflow under `.github/workflows/`.

Only an executable pytest invocation counts.  Comments, ``echo`` examples,
option values, ``continue-on-error`` jobs/steps, and jobs/steps whose ``if:``
is a literal false (``false``, ``"false"``, ``${{ false }}``) do not.  A test
path is resolved relative to the workflow step's ``src/python_run`` working
directory or must use the repo-root path.

A named file still does not count when the same command removes it:

* ``--ignore`` (the file or a directory above it) and ``--ignore-glob``
  (``fnmatch`` against the working-directory relative path, its directories
  and the file name);
* ``--deselect`` with a file path and no ``::`` (one test with ``::`` leaves
  the rest of the file running);
* ``-k``, evaluated with pytest's own expression parser where an identifier
  matches when it is a case-insensitive substring of the file name.  A false
  result (``-k zzz``, ``-k "not <stem>"``) drops the file; a true one
  (``-k "not slow"``) keeps it because part of the file runs.  A malformed
  expression, or no pytest to parse it with, drops the file.

Exit codes: 0 = every file referenced, 1 = at least one file unreferenced.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

try:
    from scripts.pytest_workflow import iter_workflow_pytest, positive_test_paths
except ModuleNotFoundError:  # Executed directly as ``python scripts/check_*.py``.
    from pytest_workflow import iter_workflow_pytest, positive_test_paths

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "src" / "python_run" / "tests"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def main() -> int:
    if not TESTS_DIR.is_dir():
        print(f"ERROR: test directory not found: {TESTS_DIR}", file=sys.stderr)
        return 1
    if not WORKFLOWS_DIR.is_dir():
        print(f"ERROR: workflow directory not found: {WORKFLOWS_DIR}", file=sys.stderr)
        return 1

    test_files = sorted(p.name for p in TESTS_DIR.glob("test_*.py"))
    if not test_files:
        # An empty directory would make this gate vacuously green, which is the
        # very thing it exists to prevent.
        print(
            f"ERROR: no test_*.py found under {TESTS_DIR.relative_to(REPO_ROOT)}; "
            "the gate would pass vacuously",
            file=sys.stderr,
        )
        return 1

    referenced: set[str] = set()
    for workflow_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        try:
            workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            print(f"ERROR: could not parse {workflow_path}: {exc}", file=sys.stderr)
            return 1
        for invocation in iter_workflow_pytest(workflow):
            if not invocation.continue_on_error:
                referenced.update(
                    positive_test_paths(invocation.argv, invocation.working_directory)
                )

    unreferenced = [name for name in test_files if name not in referenced]

    if unreferenced:
        print(
            "ERROR: these src/python_run test files are not referenced by any "
            "workflow under .github/workflows/, so CI never runs them:",
            file=sys.stderr,
        )
        for name in unreferenced:
            print(f"  - tests/{name}", file=sys.stderr)
        print(
            "\nAdd each one to the pytest invocation in "
            ".github/workflows/python-tests.yml (the 'Run runtime full tests' "
            "step), or to whichever dedicated workflow should own it.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: all {len(test_files)} src/python_run test files are referenced by "
        "a CI workflow"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
