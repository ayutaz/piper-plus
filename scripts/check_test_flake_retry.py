#!/usr/bin/env python3
"""docs/spec/test-flake-retry-contract.toml ↔ runtime retry config gate (M2 T-008).

Verifies that what the spec declares for each runtime under
[python] / [rust] / [go] / [csharp] is actually wired up in the
implementation.

Python is at `status = "phase-2"`, which means:
  (a) the runtime test depends on a pinned retry tool,
  (b) .github/workflows/python-tests.yml exercises that tool's retry flag,
      and its `--only-rerun` patterns equal [python].only_rerun, AND
  (c) every pytest command that retries, in every workflow under
      .github/workflows/, is scoped (`no-blanket-retry`): it passes
      `--only-rerun <regex>` whose regex does not match an ordinary failure
      such as `AssertionError: ...`, or a `-m` expression that only selects
      tests marked `flaky`. `--force-reruns`, `-o reruns=N` and a retry set
      through `PYTEST_ADDOPTS` count as retries too. At "phase-1" only (a)
      and (b) are enforced.

Only the argv of executable pytest commands counts (parsed by
scripts/pytest_workflow.py), so a flag in a comment (leading or trailing),
an `echo` string, or another command in the same run block neither
satisfies nor hides a retry.

Runtimes still in `status = "proposed"` are informational: we only check
that the spec entry is well-formed (so a typo cannot ship), and we DO
NOT require the dependency / flag to exist yet. Once their phase advances
the gate naturally upgrades them.

The `retry-count-max-2` invariant is enforced for every pytest command
that retries (Python: `--reruns N`, `--force-reruns N`, `-o reruns=N`).
Anything > 2 fails even at `status = "proposed"`, because the invariant is
policy, not phase.

Exit codes:
  0 -- spec aligned with implementation under current phase
  1 -- drift detected (missing dep, bad ci flag, retry > 2, etc.)
  2 -- spec / target file missing or malformed
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml


try:
    from scripts.platform_utils import force_utf8_output
    from scripts.pytest_workflow import pytest_argv, workflow_run_blocks
except ModuleNotFoundError:  # Executed directly as ``python scripts/check_*.py``.
    from platform_utils import force_utf8_output
    from pytest_workflow import pytest_argv, workflow_run_blocks


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC = REPO_ROOT / "docs" / "spec" / "test-flake-retry-contract.toml"

PYTHON_PYPROJECT = REPO_ROOT / "src" / "python_run" / "pyproject.toml"
PYTHON_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "python-tests.yml"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

# Options that make pytest-rerunfailures retry a failed test.
_RERUN_COUNT_OPTIONS = {"--reruns", "--force-reruns"}
_OVERRIDE_INI_OPTIONS = {"-o", "--override-ini"}
_MARKER_OPTIONS = {"-m", "--markexpr"}
# A failure that every scoped retry must leave alone. ``--only-rerun`` is a
# regex searched in ``"<ExceptionType>: <message>"`` (pytest-rerunfailures), so
# a pattern such as ``.*`` or ``Error`` reruns every failure again.
_ORDINARY_FAILURES = (
    "AssertionError: assert 1 == 2",
    "ValueError: unexpected value",
    "TypeError: unsupported operand",
)

# Phases that REQUIRE the runtime entry to be reflected in real config.
ENFORCING_PHASES = {"phase-1", "phase-2"}
SCOPE_ENFORCING_PHASES = {"phase-2"}


@dataclass(frozen=True)
class RetryCommand:
    """A pytest command that asks pytest-rerunfailures to retry failures."""

    workflow: str
    argv: tuple[str, ...]
    reruns: int
    only_rerun: tuple[str, ...]
    marker_expressions: tuple[str, ...]

    def display(self) -> str:
        text = " ".join(self.argv)
        return text if len(text) <= 120 else text[:117] + "..."


def _load_workflow(workflow_path: Path) -> object:
    # CSafeLoader is several times faster; this gate reads every workflow.
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=loader)  # noqa: S506


def _option_value(argv: tuple[str, ...], index: int) -> tuple[str, str | None, int]:
    """Return ``(option, value, next_index)`` for the token at ``index``."""
    token = argv[index]
    if token.startswith("--") and "=" in token:
        option, value = token.split("=", 1)
        return option, value, index + 1
    if index + 1 < len(argv):
        return token, argv[index + 1], index + 2
    return token, None, index + 1


def _retry_command(workflow: str, argv: tuple[str, ...]) -> RetryCommand | None:
    """Parse the retry options of one pytest argv (``argv[0]`` is pytest)."""
    reruns: list[int] = []
    only_rerun: list[str] = []
    markers: list[str] = []
    index = 1
    while index < len(argv):
        token = argv[index]
        name = token.split("=", 1)[0]
        if name in _RERUN_COUNT_OPTIONS:
            _, value, index = _option_value(argv, index)
            reruns.append(int(value) if value and value.isdigit() else -1)
            continue
        if name in _OVERRIDE_INI_OPTIONS:
            _, value, index = _option_value(argv, index)
            key, _, ini_value = (value or "").partition("=")
            if key.strip() == "reruns":
                ini_value = ini_value.strip()
                reruns.append(int(ini_value) if ini_value.isdigit() else -1)
            elif key.strip() == "only_rerun" and ini_value.strip():
                only_rerun.append(ini_value.strip())
            continue
        if name == "--only-rerun":
            _, value, index = _option_value(argv, index)
            if value:
                only_rerun.append(value)
            continue
        if name in _MARKER_OPTIONS:
            _, value, index = _option_value(argv, index)
            if value is not None:
                markers.append(value)
            continue
        index += 1
    if not reruns:
        return None
    # An unparsable count (-1) is reported as above the limit.
    count = max(reruns) if all(n >= 0 for n in reruns) else 10**6
    return RetryCommand(workflow, argv, count, tuple(only_rerun), tuple(markers))


_MARKER_TOKEN = re.compile(r"\s*(\(|\)|[^\s()]+)")


def _evaluate_marker_expression(
    expression: str, present: set[str], default: bool
) -> bool:
    """Evaluate a pytest ``-m`` expression (``and`` / ``or`` / ``not`` / parens).

    ``present`` markers are true, ``flaky`` is false unless listed, and every
    other marker is ``default``. A small parser keeps this gate free of a
    pytest dependency (CI runs it with PyYAML only). Raises ``SyntaxError`` on
    an expression it cannot read; marker arguments such as ``m(x=1)`` are not
    supported and count as unreadable.
    """
    tokens = [m.group(1) for m in _MARKER_TOKEN.finditer(expression)]
    if "".join(tokens) != re.sub(r"\s+", "", expression):
        raise SyntaxError(expression)
    position = 0

    def peek() -> str | None:
        return tokens[position] if position < len(tokens) else None

    def take() -> str:
        nonlocal position
        if position >= len(tokens):
            raise SyntaxError(expression)
        position += 1
        return tokens[position - 1]

    def parse_or() -> bool:
        value = parse_and()
        while peek() == "or":
            take()
            right = parse_and()
            value = value or right
        return value

    def parse_and() -> bool:
        value = parse_not()
        while peek() == "and":
            take()
            right = parse_not()
            value = value and right
        return value

    def parse_not() -> bool:
        token = take()
        if token == "not":
            return not parse_not()
        if token == "(":
            value = parse_or()
            if take() != ")":
                raise SyntaxError(expression)
            return value
        if token in {")", "and", "or"} or not re.fullmatch(r"[\w.:+\-\[\]]+", token):
            raise SyntaxError(expression)
        if token in present:
            return True
        return False if token == "flaky" else default

    value = parse_or()
    if position != len(tokens):
        raise SyntaxError(expression)
    return value


def _requires_flaky_marker(expression: str) -> bool:
    """True when ``-m expression`` can only select tests marked ``flaky``.

    Evaluate the expression with ``flaky`` absent, once with every other
    marker present and once with every other marker absent. ``not flaky`` or
    ``unit or flaky`` select unmarked tests in one of those cases. An
    unreadable expression does not count as scoped.
    """
    if not expression.strip():
        return False
    try:
        return not any(
            _evaluate_marker_expression(expression, set(), default)
            for default in (True, False)
        )
    except SyntaxError:
        return False


def _only_rerun_is_narrow(pattern: str) -> bool:
    try:
        compiled = re.compile(pattern)
    except re.error:
        return False
    return not any(compiled.search(failure) for failure in _ORDINARY_FAILURES)


def retry_commands(workflow_path: Path, document: object = None) -> list[RetryCommand]:
    """Retrying pytest commands in the executable ``run:`` steps of a workflow.

    Uses the shell-aware parser of scripts/pytest_workflow.py, so a flag in a
    comment (leading or trailing), an ``echo`` string, or a non-pytest command
    does not count.
    """
    if document is None:
        document = _load_workflow(workflow_path)
    commands: list[RetryCommand] = []
    for block in workflow_run_blocks(document):
        for argv in pytest_argv(block):
            command = _retry_command(workflow_path.name, argv)
            if command is not None:
                commands.append(command)
    return commands


def _addopts_retries(document: object) -> list[str]:
    """``PYTEST_ADDOPTS`` values that turn on retries for every pytest run."""
    found: list[str] = []

    def has_retry(value: str) -> bool:
        try:
            tokens = shlex.split(value)
        except ValueError:
            tokens = value.split()
        return any(
            token.split("=", 1)[0] in _RERUN_COUNT_OPTIONS
            or token.startswith("reruns=")
            for token in tokens
        )

    def visit(value: object) -> None:
        if isinstance(value, dict):
            env = value.get("env")
            if isinstance(env, dict):
                addopts = env.get("PYTEST_ADDOPTS")
                if isinstance(addopts, str) and has_retry(addopts):
                    found.append(addopts)
            run = value.get("run")
            if isinstance(run, str):
                for line in run.splitlines():
                    try:
                        tokens = shlex.split(line, comments=True)
                    except ValueError:
                        continue
                    for token in tokens:
                        key, sep, assigned = token.partition("=")
                        if sep and key == "PYTEST_ADDOPTS" and has_retry(assigned):
                            found.append(assigned)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(document)
    return found


def _silent_zero_log(*, runtimes_seen: int, runtimes_enforced: int) -> None:
    msg = (
        f"Collected retry policies (runtimes={runtimes_seen}, "
        f"enforced={runtimes_enforced})"
    )
    print(msg, file=sys.stderr)
    if runtimes_seen == 0:
        print(
            "::warning::test-flake-retry-contract has zero runtimes — "
            "did the [meta].applies_to list shrink unintentionally?",
            file=sys.stderr,
        )


def load_spec(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return tomllib.loads(path.read_text(encoding="utf-8"))


def check_python(
    spec_entry: dict,
    retry_max: int,
    pyproject_path: Path,
    workflow_path: Path,
    other_workflows: Iterable[Path] = (),
) -> list[str]:
    """Check the Python retry policy.

    ``workflow_path`` (python-tests.yml) must retry when the phase enforces.
    The retry-count limit, the scope rule and the ``PYTEST_ADDOPTS`` ban apply
    to it and to every workflow in ``other_workflows``.
    """
    errors: list[str] = []
    status = spec_entry.get("status")
    enforcing = status in ENFORCING_PHASES
    scope_enforcing = status in SCOPE_ENFORCING_PHASES

    package = spec_entry.get("package")
    if not package:
        errors.append("[python].package missing in spec")

    # 1. pyproject dependency wired up (when enforcing).
    if enforcing:
        if not pyproject_path.exists():
            errors.append(f"[python] pyproject.toml missing: {pyproject_path}")
        else:
            text = pyproject_path.read_text(encoding="utf-8")
            if package and package not in text:
                errors.append(
                    f"[python] {pyproject_path.name} does not pin "
                    f"'{package}' (required by status={status})"
                )

    # 2. Read the pytest argv of each executable command, so comments, echo
    # strings and other commands in the same run block cannot satisfy or hide
    # a retry, and check each command on its own.
    if not workflow_path.exists():
        if enforcing:
            errors.append(f"[python] workflow missing: {workflow_path}")
        return errors

    resolved_main = workflow_path.resolve()
    workflows = [workflow_path] + [
        path for path in other_workflows if path.resolve() != resolved_main
    ]
    for path in workflows:
        try:
            document = _load_workflow(path)
            commands = retry_commands(path, document)
            addopts = _addopts_retries(document)
        except yaml.YAMLError as exc:
            errors.append(f"[python] could not parse {path.name}: {exc}")
            continue
        if path is workflow_path and enforcing and not commands:
            errors.append(
                f"[python] {path.name} has no `--reruns N` step "
                f"but spec status={status} requires one"
            )
        for value in addopts:
            errors.append(
                f"[python] {path.name} sets PYTEST_ADDOPTS={value!r}, which "
                "retries every pytest run; put the retry options on the "
                "pytest command line instead"
            )
        for command in commands:
            if command.reruns > retry_max:
                errors.append(
                    f"[python] {path.name} retries up to {command.reruns} times "
                    f"(invariant: retry-count-max-{retry_max}): {command.display()}"
                )
            canonical = spec_entry.get("only_rerun")
            if path is workflow_path and canonical:
                for pattern in command.only_rerun:
                    if pattern != canonical:
                        errors.append(
                            f"[python] {path.name} passes --only-rerun "
                            f"{pattern!r}, not the spec's [python].only_rerun "
                            f"{canonical!r}: {command.display()}"
                        )
            if not scope_enforcing:
                continue
            narrow = [p for p in command.only_rerun if _only_rerun_is_narrow(p)]
            wide = [p for p in command.only_rerun if not _only_rerun_is_narrow(p)]
            flaky_only = any(
                _requires_flaky_marker(expr) for expr in command.marker_expressions
            )
            # pytest-rerunfailures reruns a failure that matches ANY
            # --only-rerun pattern, so a single wide pattern unscopes it.
            if wide or not (narrow or flaky_only):
                errors.append(
                    f"[python] {path.name} retries every failure "
                    "(no-blanket-retry): scope it with `--only-rerun <regex>` "
                    "for transient errors only, or `-m` with a `flaky`-only "
                    f"marker expression: {command.display()}"
                )
    return errors


def check_proposed_runtime(name: str, spec_entry: dict) -> list[str]:
    """Validate the shape of a proposed-phase entry (no impl checks)."""
    errors: list[str] = []
    if "status" not in spec_entry:
        errors.append(f"[{name}].status missing")
    if "package" not in spec_entry:
        errors.append(f"[{name}].package missing")
    if "ci_flag" not in spec_entry:
        errors.append(f"[{name}].ci_flag missing")
    return errors


def check(spec: dict) -> tuple[list[str], int, int]:
    """Returns (errors, runtimes_seen, runtimes_enforced)."""
    errors: list[str] = []
    meta = spec.get("meta", {})
    applies_to = list(meta.get("applies_to", []))
    retry_max = int(meta.get("retry_count_max", 2))

    enforced = 0
    for name in applies_to:
        entry = spec.get(name)
        if not isinstance(entry, dict):
            errors.append(f"[{name}] section missing (declared in applies_to)")
            continue
        if entry.get("status") in ENFORCING_PHASES:
            enforced += 1
        if name == "python":
            errors.extend(
                check_python(
                    entry,
                    retry_max,
                    PYTHON_PYPROJECT,
                    PYTHON_WORKFLOW,
                    sorted(WORKFLOWS_DIR.glob("*.yml"))
                    + sorted(WORKFLOWS_DIR.glob("*.yaml")),
                )
            )
        else:
            errors.extend(check_proposed_runtime(name, entry))

    invariants = spec.get("invariants", [])
    invariant_names = {inv.get("name") for inv in invariants}
    required = {"no-blanket-retry", "retry-count-max-2", "ci-only-retry"}
    missing = required - invariant_names
    if missing:
        errors.append(
            f"[[invariants]] missing required: {sorted(missing)}; "
            "do not remove invariants — they are policy, not phase."
        )

    return errors, len(applies_to), enforced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    args = parser.parse_args(argv)

    try:
        spec = load_spec(args.spec)
    except FileNotFoundError:
        print(f"ERROR: spec missing: {args.spec}", file=sys.stderr)
        return 2
    except tomllib.TOMLDecodeError as exc:
        print(f"ERROR: spec malformed: {exc}", file=sys.stderr)
        return 2

    errors, seen, enforced = check(spec)
    _silent_zero_log(runtimes_seen=seen, runtimes_enforced=enforced)

    if errors:
        print(
            f"test-flake-retry-contract drift ({len(errors)} issues):", file=sys.stderr
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("test-flake-retry-contract aligned with implementation", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
