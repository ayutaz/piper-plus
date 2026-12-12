"""Small, shell-aware helpers for finding pytest commands in workflows.

Workflow gates must inspect executable ``run:`` commands.  Searching YAML text
also counts comments, ``echo`` examples, and values of exclusion options as
tests that CI runs.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path


_PYTEST_NAMES = {"pytest", "py.test"}
_VALUE_OPTIONS = {
    "-c",
    "-k",
    "-m",
    "-o",
    "--basetemp",
    "--confcutdir",
    "--cov",
    "--cov-report",
    "--deselect",
    "--ignore",
    "--junitxml",
    "--keyword",
    "--maxfail",
    "--override-ini",
    "--rootdir",
    "--tb",
}
_EXCLUSION_OPTIONS = {"-k", "--keyword", "--deselect", "--ignore"}


@dataclass(frozen=True)
class PytestInvocation:
    argv: tuple[str, ...]
    continue_on_error: bool = False
    working_directory: str | None = None


def workflow_run_blocks(document: object) -> Iterator[str]:
    """Yield YAML ``run:`` block values, excluding non-string values."""
    if isinstance(document, dict):
        run = document.get("run")
        if isinstance(run, str):
            yield run
        for child in document.values():
            yield from workflow_run_blocks(child)
    elif isinstance(document, list):
        for child in document:
            yield from workflow_run_blocks(child)


def _logical_lines(block: str) -> Iterator[str]:
    pending = ""
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if pending:
            line = f"{pending} {line}"
        if line.endswith("\\"):
            pending = line[:-1].rstrip()
            continue
        yield line
        pending = ""
    if pending:
        yield pending


def _pytest_index(argv: Sequence[str]) -> int | None:
    """Return the pytest command index for a real command, not ``echo``."""
    if not argv:
        return None

    # Ignore shell environment assignments before the executable.
    start = 0
    while start < len(argv) and "=" in argv[start] and not argv[start].startswith("-"):
        start += 1
    command = list(argv[start:])
    if not command:
        return None

    if Path(command[0]).name in _PYTEST_NAMES:
        return start

    def is_python(token: str) -> bool:
        return bool(re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", Path(token).name))

    if len(command) >= 3 and is_python(command[0]) and command[1] == "-m":
        if Path(command[2]).name in _PYTEST_NAMES:
            return start + 2

    if command[0] == "uv":
        try:
            run_index = command.index("run", 1)
        except ValueError:
            return None
        candidate = run_index + 1
        while candidate < len(command) and command[candidate].startswith("-"):
            candidate += 1
        if candidate < len(command) and Path(command[candidate]).name in _PYTEST_NAMES:
            return start + candidate
        if (
            candidate + 2 < len(command)
            and is_python(command[candidate])
            and command[candidate + 1] == "-m"
            and Path(command[candidate + 2]).name in _PYTEST_NAMES
        ):
            return start + candidate + 2
    return None


def pytest_argv(block: str) -> Iterator[tuple[str, ...]]:
    """Yield argv tuples for executable pytest commands in a shell block."""
    for line in _logical_lines(block):
        try:
            argv = shlex.split(line, comments=True, posix=True)
        except ValueError:
            continue
        index = _pytest_index(argv)
        if index is not None:
            yield tuple(argv[index:])


def pytest_invocations(
    block: str, working_directory: str | None = None
) -> Iterator[PytestInvocation]:
    """Yield pytest commands while tracking simple ``cd`` workflow steps."""
    cwd = working_directory
    for line in _logical_lines(block):
        try:
            argv = shlex.split(line, comments=True, posix=True)
        except ValueError:
            continue
        if len(argv) >= 2 and argv[0] == "cd":
            cwd = argv[1]
        index = _pytest_index(argv)
        if index is not None:
            yield PytestInvocation(tuple(argv[index:]), working_directory=cwd)


def _option_value(argv: Sequence[str], index: int) -> tuple[str | None, int]:
    token = argv[index]
    if "=" in token and token.startswith("--"):
        return token.split("=", 1)[1], index + 1
    if token in _VALUE_OPTIONS and index + 1 < len(argv):
        return argv[index + 1], index + 2
    return None, index + 1


def exclusion_args(argv: Sequence[str]) -> tuple[str, ...]:
    """Return only pytest options that remove tests from a collection."""
    result: list[str] = []
    index = 1  # argv[0] is the pytest executable
    while index < len(argv):
        token = argv[index]
        option = token.split("=", 1)[0]
        if option in _EXCLUSION_OPTIONS:
            value, next_index = _option_value(argv, index)
            if value is not None:
                if "=" in token:
                    result.append(token)
                else:
                    result.extend((token, value))
            index = next_index
            continue
        index += 1
    return tuple(result)


def positive_test_paths(
    argv: Sequence[str], working_directory: str | None = None
) -> set[str]:
    """Return explicit test-file arguments, excluding option values."""
    paths: set[str] = set()
    keyword_expressions: list[str] = []
    ignored_files: set[str] = set()
    index = 1
    while index < len(argv):
        token = argv[index]
        option = token.split("=", 1)[0]
        if token == "--":
            paths.update(argv[index + 1 :])
            break
        if token.startswith("-"):
            value, next_index = _option_value(argv, index)
            if option in {"-k", "--keyword"} and value is not None:
                keyword_expressions.append(value)
            elif option == "--ignore" and value is not None:
                ignored_files.add(Path(value).name)
            index = next_index
            continue
        if not token.endswith(".py"):
            index += 1
            continue
        token_path = Path(token).as_posix()
        runtime_relative = token_path.startswith("src/python_run/tests/") or (
            working_directory is not None
            and working_directory.rstrip("/").endswith("src/python_run")
            and token_path.startswith("tests/")
        )
        if runtime_relative and (
            "test_" in Path(token).name or token.endswith("_test.py")
        ):
            paths.add(Path(token).name)
        index += 1
    paths -= ignored_files
    for expression in keyword_expressions:
        paths = {
            path
            for path in paths
            if not re.search(
                rf"\bnot\s+\(?\s*{re.escape(Path(path).stem)}\b", expression
            )
        }
    return paths


def _truthy_flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no"}
    return bool(value)


def iter_workflow_pytest(document: object) -> Iterable[PytestInvocation]:
    """Yield pytest argv and continue-on-error state from workflow steps."""
    if not isinstance(document, dict):
        return
    jobs = document.get("jobs")
    if not isinstance(jobs, dict):
        return
    for job in jobs.values():
        if not isinstance(job, dict):
            continue
        job_continue = _truthy_flag(job.get("continue-on-error"))
        steps = job.get("steps")
        if not isinstance(steps, list):
            continue
        job_working_directory = (
            job.get("defaults", {}).get("run", {}).get("working-directory")
            if isinstance(job.get("defaults"), dict)
            else None
        )
        for step in steps:
            if not isinstance(step, dict) or not isinstance(step.get("run"), str):
                continue
            step_continue = job_continue or _truthy_flag(step.get("continue-on-error"))
            working_directory = step.get("working-directory", job_working_directory)
            for invocation in pytest_invocations(step["run"], working_directory):
                yield PytestInvocation(
                    invocation.argv, step_continue, invocation.working_directory
                )
