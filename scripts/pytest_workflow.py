"""Small, shell-aware helpers for finding pytest commands in workflows.

Workflow gates must inspect executable ``run:`` commands.  Searching YAML text
also counts comments, ``echo`` examples, and values of exclusion options as
tests that CI runs.

Jobs and steps whose ``if:`` can never be true (``false``, ``"false"``,
``${{ false }}``) are skipped: their pytest commands never execute.  Any other
condition is treated as one that may run.

``positive_test_paths`` drops a file that pytest would not run because of
``--ignore``, ``--ignore-glob``, a whole-file ``--deselect`` or a ``-k``
expression that cannot select it (see ``_keyword_may_select``).
"""

from __future__ import annotations

import fnmatch
import posixpath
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
    "--ignore-glob",
    "--junitxml",
    "--keyword",
    "--maxfail",
    "--override-ini",
    "--rootdir",
    "--tb",
}
_EXCLUSION_OPTIONS = {"-k", "--keyword", "--deselect", "--ignore", "--ignore-glob"}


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


def _normalized(path: str) -> str:
    """Posix form without ``./`` so that option values compare to paths."""
    normalized = posixpath.normpath(Path(path).as_posix()) if path else path
    return "" if normalized == "." else normalized


def _parents(path: str) -> list[str]:
    parts = path.split("/")
    return ["/".join(parts[:end]) for end in range(1, len(parts))]


def _is_ignored(path: str, name: str, value: str) -> bool:
    """``--ignore`` names a file or a directory that contains it."""
    value = _normalized(value)
    return value in {path, name, *_parents(path)}


def _is_glob_ignored(path: str, name: str, pattern: str) -> bool:
    """``--ignore-glob`` as pytest applies it: to the file and its directories.

    pytest makes the glob absolute from the working directory and matches it
    with ``fnmatch`` (``*`` crosses ``/``).  Matching the working-directory
    relative path, its parent directories and the bare file name covers that.
    """
    pattern = _normalized(pattern)
    return any(
        fnmatch.fnmatchcase(candidate, pattern)
        for candidate in (path, name, *_parents(path))
    )


def _is_deselected(path: str, name: str, value: str) -> bool:
    """A ``--deselect`` value without ``::`` removes the whole file.

    pytest deselects every node id that starts with the value.  A value with
    ``::`` names one test (or class) and leaves the rest of the file running,
    except a bare trailing ``::`` which still prefixes every test of the file.
    Node ids are relative to the rootdir, which may differ from the working
    directory, so the value is compared with every plausible spelling of the
    path; removing too much only makes the gate stricter.
    """
    if value.endswith("::"):
        value = value[:-2]
    if "::" in value:
        return False
    value = _normalized(value)
    forms = {path, f"tests/{name}", f"src/python_run/tests/{name}"}
    return any(form.startswith(value) for form in forms)


def _keyword_may_select(expression: str, name: str) -> bool:
    """Whether ``-k expression`` can select tests of the file ``name``.

    The expression is evaluated with pytest's own parser.  An identifier is
    true when it is a case-insensitive substring of the file name (pytest
    matches the module node name the same way).  Identifiers that name
    functions or markers are therefore false, so ``-k "not slow"`` keeps the
    file (part of it runs) while ``-k zzz`` drops it (nothing is certain to
    run).  An empty expression is no filter, as in pytest.
    """
    if not expression.strip():
        return True
    try:
        from _pytest.mark.expression import Expression
    except ImportError:
        # Without pytest the expression cannot be judged.  Not counting the
        # file keeps the gate from passing on a guess.
        return False
    try:
        compiled = Expression.compile(expression)
    except Exception:
        # SyntaxError on pytest >= 8, ParseError on older releases.  pytest
        # itself would stop with a usage error, so no test of the file runs.
        return False

    lowered = name.lower()

    def matcher(identifier: str, /, **kwargs: object) -> bool:
        # pytest 8+ passes kwargs for ``name(arg=...)``; ``-k`` rejects them
        # with a usage error, so treat them as unsupported.
        if kwargs:
            raise ValueError("-k does not accept call arguments")
        return identifier.lower() in lowered

    try:
        return bool(compiled.evaluate(matcher))
    except Exception:
        # Same as a parse failure: pytest would not run the file.
        return False


def positive_test_paths(
    argv: Sequence[str], working_directory: str | None = None
) -> set[str]:
    """Return explicit runtime test-file names that pytest would run.

    Option values are never positive paths.  A file is dropped when
    ``--ignore`` / ``--ignore-glob`` / a whole-file ``--deselect`` removes it,
    or when a ``-k`` expression cannot select it.
    """
    candidates: list[tuple[str, str]] = []  # (file name, cwd-relative path)
    keyword_expressions: list[str] = []
    ignored: list[str] = []
    ignored_globs: list[str] = []
    deselected: list[str] = []

    def add_candidate(token: str) -> None:
        if not token.endswith(".py"):
            return
        token_path = _normalized(token)
        runtime_relative = token_path.startswith("src/python_run/tests/") or (
            working_directory is not None
            and working_directory.rstrip("/").endswith("src/python_run")
            and token_path.startswith("tests/")
        )
        name = Path(token).name
        if runtime_relative and ("test_" in name or token.endswith("_test.py")):
            candidates.append((name, token_path))

    index = 1
    while index < len(argv):
        token = argv[index]
        option = token.split("=", 1)[0]
        if token == "--":
            for rest in argv[index + 1 :]:
                add_candidate(rest)
            break
        if token.startswith("-"):
            if token.startswith("-k") and not token.startswith("--") and len(token) > 2:
                keyword_expressions.append(token[2:])  # ``-kEXPR``
                index += 1
                continue
            value, next_index = _option_value(argv, index)
            if value is not None:
                if option in {"-k", "--keyword"}:
                    keyword_expressions.append(value)
                elif option == "--ignore":
                    ignored.append(value)
                elif option == "--ignore-glob":
                    ignored_globs.append(value)
                elif option == "--deselect":
                    deselected.append(value)
            index = next_index
            continue
        add_candidate(token)
        index += 1

    paths: set[str] = set()
    for name, path in candidates:
        if any(_is_ignored(path, name, value) for value in ignored):
            continue
        if any(_is_glob_ignored(path, name, value) for value in ignored_globs):
            continue
        if any(_is_deselected(path, name, value) for value in deselected):
            continue
        # pytest keeps only the last ``-k``; requiring every one to select
        # the file is stricter and never counts a file that does not run.
        if not all(_keyword_may_select(expr, name) for expr in keyword_expressions):
            continue
        paths.add(name)
    return paths


_NEVER_TRUE_EXPRESSION = re.compile(r"\$\{\{\s*false\s*\}\}", re.IGNORECASE)


def never_runs(condition: object) -> bool:
    """Whether a job/step ``if:`` value can never be true.

    Only literal false forms count: YAML ``false``, the string ``false`` and
    ``${{ false }}`` (any spacing).  Other expressions may be true at run
    time and are treated as running.
    """
    if isinstance(condition, bool):
        return condition is False
    if isinstance(condition, str):
        text = condition.strip()
        return text.lower() == "false" or bool(_NEVER_TRUE_EXPRESSION.fullmatch(text))
    return False


def _truthy_flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no"}
    return bool(value)


def iter_workflow_pytest(document: object) -> Iterable[PytestInvocation]:
    """Yield pytest argv and continue-on-error state from workflow steps.

    Jobs and steps whose ``if:`` never holds (see ``never_runs``) are not
    yielded, because their commands never execute.
    """
    if not isinstance(document, dict):
        return
    jobs = document.get("jobs")
    if not isinstance(jobs, dict):
        return
    for job in jobs.values():
        if not isinstance(job, dict) or never_runs(job.get("if")):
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
            if never_runs(step.get("if")):
                continue
            step_continue = job_continue or _truthy_flag(step.get("continue-on-error"))
            working_directory = step.get("working-directory", job_working_directory)
            for invocation in pytest_invocations(step["run"], working_directory):
                yield PytestInvocation(
                    invocation.argv, step_continue, invocation.working_directory
                )
