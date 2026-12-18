#!/usr/bin/env python3
"""Require ``reason=...`` on every Python test skip.

Background:
    The repo has ~139 ``@pytest.mark.skip`` / ``pytest.skip(...)`` calls in
    ``src/python/tests/`` and ``src/python_run/tests/``. A subset of them
    have no ``reason=`` argument, which means:

      - ``pytest -v`` shows them as "SKIPPED" with an empty justification.
      - Reviewers can't tell whether a skip is permanent (dependency missing
        in CI), temporary (waiting on a fix), or accidental (someone testing
        locally and forgot to remove the decorator).
      - When the skip eventually becomes unnecessary, no one knows.

This script statically parses test files (no imports executed) and flags
any of:

    @pytest.mark.skip()                              # bare
    @pytest.mark.skip                                 # decorator-without-call
    @pytest.mark.skipif(condition)                    # 1-arg, no reason
    pytest.skip("foo")                                # OK: positional message
    pytest.skip()                                     # FAIL: empty
    pytest.skip(reason="bar")                         # OK: kwarg
    pytestmark = pytest.mark.skip                     # FAIL: module-level bare
    pytestmark = [pytest.mark.unit, pytest.mark.skip] # FAIL: inside a list/tuple
    pytest.param(1, marks=pytest.mark.skip)           # FAIL: bare mark anywhere
    pytest.importorskip("torch")                      # OK: literal module name
    pytest.importorskip(name)                         # FAIL: non-literal, no reason
    pytest.importorskip(name, reason="optional")      # OK
    pytest.importorskip("torch", reason="")           # FAIL: explicit empty

Every skip-like call is checked wherever it appears (decorators, ``pytestmark``
in any form including list / tuple / annotated assignment, ``pytest.param``
marks, ``request.applymarker(...)``, plain calls). A bare reference to
``pytest.mark.skip`` / ``pytest.mark.skipif`` that is not called is always a
violation, since the mark then carries no reason.

Name resolution:
    Names are resolved per file from ``import pytest [as X]``,
    ``from pytest import mark / skip / importorskip [as Y]``,
    ``from pytest import *`` and simple re-bindings such as
    ``mark = pytest.mark``. Imports inside functions count too. The bare name
    ``pytest`` is always treated as the pytest module. A ``mark`` that was not
    bound from pytest (e.g. a local class) is ignored.

importorskip policy:
    ``importorskip("x")`` with a string-literal module name passes without
    ``reason=``: pytest then builds the reason itself as
    ``could not import 'x': ...``, which names the module, so the
    ``reason_pattern`` of a wildcard entry in the skip allowlist
    (``test-skip-allowlist.toml`` in the spec directory) can still match it.
    This gate never reads that file. When the module
    name is not a string literal (variable, f-string, expression), a non-empty
    ``reason=`` (or third positional argument) is required. An explicitly
    empty / whitespace-only reason always fails, because pytest then uses the
    empty string instead of the generated message.

Detection is conservative: missing reason on a skipif's *first* arg
(condition) is acceptable; only the absence of a reason kwarg or string
arg matters.

Exit codes:
    0 -- every skip has a non-empty reason
    1 -- one or more skips lack a reason

Scope:
    By default, runs on staged Python files passed via argv (the pre-commit
    convention). When run with no argv, walks all ``src/**/tests/**/*.py``
    files.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

# Glob roots for full-repo scan fallback.
TEST_ROOTS: tuple[str, ...] = (
    "src/python/tests",
    "src/python_run/tests",
    "src/python/g2p/tests",
    "tests",
    "test",
)


def _has_nonempty_reason_kwarg(call: ast.Call) -> bool:
    """Return True if ``call`` has a ``reason=...`` kwarg with non-empty value.

    Accepts plain strings, f-strings (``ast.JoinedStr``), and any other
    expression — only an empty literal string is rejected. Variables /
    function calls / expressions are assumed to evaluate to a meaningful
    reason; we can't determine that statically.
    """
    for kw in call.keywords:
        if kw.arg != "reason":
            continue
        val = kw.value
        # Empty literal "" → not a reason.
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return bool(val.value.strip())
        # f-string / variable / expression → assume meaningful.
        return True
    return False


def _call_has_reason(call: ast.Call, kind: str) -> bool:
    """Return True if a skip-like call has a non-empty reason.

    ``kind`` is ``"skip"`` or ``"skipif"``.

    - For ``skip``: any positional arg (string / f-string / expr) OR
      ``reason=`` kwarg with non-empty value.
    - For ``skipif``: must have ``reason=`` kwarg (positional[0] is condition).
    """
    if _has_nonempty_reason_kwarg(call):
        return True
    if kind == "skipif":
        return False
    # skip with positional argument — accept any non-empty literal,
    # any f-string, or any expression. Only `pytest.skip()` with zero
    # args (or an empty literal) fails.
    if call.args:
        first = call.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return bool(first.value.strip())
        # Non-string constant, f-string, name, call, etc. — accept.
        return True
    return False


_PYTEST = "pytest"
_MARK = "pytest.mark"
# Names re-exported by ``from pytest import *`` that matter here.
_STAR_NAMES: dict[str, str] = {
    "mark": _MARK,
    "skip": "pytest.skip",
    "importorskip": "pytest.importorskip",
}
# Qualified targets an alias may be bound to.
_ALIASABLE: frozenset[str] = frozenset({_PYTEST, *_STAR_NAMES.values()})
_SKIP_MARKS: frozenset[str] = frozenset({"pytest.mark.skip", "pytest.mark.skipif"})


def _resolve(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Return the qualified pytest name ``node`` refers to, or None.

    ``pytest`` / ``pytest.mark`` / ``pytest.skip`` / ``pytest.mark.skip`` ...
    """
    if isinstance(node, ast.Name):
        if node.id in aliases:
            return aliases[node.id]
        return _PYTEST if node.id == "pytest" else None
    if isinstance(node, ast.Attribute):
        base = _resolve(node.value, aliases)
        if base in (_PYTEST, _MARK):
            return f"{base}.{node.attr}"
    return None


def _collect_aliases(tree: ast.AST) -> dict[str, str]:
    """Map local names to the pytest objects they are bound to."""
    aliases: dict[str, str] = {}
    assigns: list[ast.Assign] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest":
                    aliases[alias.asname or "pytest"] = _PYTEST
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for alias in node.names:
                if alias.name == "*":
                    for name, target in _STAR_NAMES.items():
                        aliases.setdefault(name, target)
                elif alias.name in _STAR_NAMES:
                    aliases[alias.asname or alias.name] = _STAR_NAMES[alias.name]
        elif isinstance(node, ast.Assign):
            assigns.append(node)
    # Re-bindings such as ``mark = pytest.mark``; iterate so chains resolve.
    changed = True
    while changed:
        changed = False
        for node in assigns:
            target = _resolve(node.value, aliases)
            if target not in _ALIASABLE:
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and aliases.get(tgt.id) != target:
                    aliases[tgt.id] = target
                    changed = True
    return aliases


def _importorskip_has_reason(call: ast.Call) -> bool:
    """Apply the importorskip policy described in the module docstring."""
    reason: ast.expr | None = None
    for kw in call.keywords:
        if kw.arg == "reason":
            reason = kw.value
    if reason is None and len(call.args) >= 3:
        reason = call.args[2]
    if reason is not None and not (
        isinstance(reason, ast.Constant) and reason.value is None
    ):
        if isinstance(reason, ast.Constant) and isinstance(reason.value, str):
            return bool(reason.value.strip())
        return True
    modname: ast.expr | None = call.args[0] if call.args else None
    if modname is None:
        for kw in call.keywords:
            if kw.arg == "modname":
                modname = kw.value
    return (
        isinstance(modname, ast.Constant)
        and isinstance(modname.value, str)
        and bool(modname.value.strip())
    )


def _check_file(path: Path) -> list[tuple[int, str]]:
    """Return list of ``(line_no, snippet)`` for every reasonless skip."""
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return []

    violations: list[tuple[int, str]] = []
    source_lines = text.splitlines()

    def snippet(lineno: int) -> str:
        idx = lineno - 1
        if 0 <= idx < len(source_lines):
            return source_lines[idx].strip()
        return ""

    aliases = _collect_aliases(tree)
    called: set[int] = {
        id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = _resolve(node.func, aliases)
            if target in ("pytest.skip", "pytest.mark.skip"):
                ok = _call_has_reason(node, "skip")
            elif target == "pytest.mark.skipif":
                ok = _call_has_reason(node, "skipif")
            elif target == "pytest.importorskip":
                ok = _importorskip_has_reason(node)
            else:
                continue
            if not ok:
                violations.append((node.lineno, snippet(node.lineno)))
        elif isinstance(node, (ast.Attribute, ast.Name)) and id(node) not in called:
            # Bare ``@pytest.mark.skip`` / ``pytestmark = [..., mark.skip]`` /
            # ``pytest.param(..., marks=pytest.mark.skip)``.
            if _resolve(node, aliases) in _SKIP_MARKS:
                violations.append((node.lineno, snippet(node.lineno)))

    violations.sort()
    return violations


def _gather_paths(argv: list[str]) -> list[Path]:
    """Resolve paths from argv (pre-commit) or test roots (manual)."""
    if argv:
        return [Path(p) for p in argv if p.endswith(".py")]
    paths: list[Path] = []
    for root in TEST_ROOTS:
        base = REPO_ROOT / root
        if base.exists():
            paths.extend(base.rglob("test_*.py"))
            paths.extend(base.rglob("*_test.py"))
    return paths


def main(argv: list[str]) -> int:
    paths = _gather_paths(argv)
    if not paths:
        return 0

    failures: list[tuple[str, int, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        # Only check files inside a tests/ directory.
        if "tests" not in path.parts and "test" not in path.parts:
            continue
        try:
            rel = str(path.resolve().relative_to(REPO_ROOT))
        except ValueError:
            rel = str(path)
        for line_no, snippet in _check_file(path):
            failures.append((rel, line_no, snippet))

    if not failures:
        print(
            f"OK: scanned {len(paths)} test file(s); every pytest skip has "
            "a non-empty reason."
        )
        return 0

    print(
        f"ERROR: {len(failures)} pytest skip(s) without a `reason=` argument:",
        file=sys.stderr,
    )
    for rel, line_no, snippet in failures:
        print(f"  {rel}:{line_no}: {snippet}", file=sys.stderr)
    print(
        "\nWhy: skips without reasons accumulate as silent technical debt. "
        "Reviewers can't tell if the skip is temporary, permanent, or "
        "accidental. Every skip should self-document.",
        file=sys.stderr,
    )
    print(
        "\nFix: add a reason. Examples:",
        file=sys.stderr,
    )
    print(
        '  @pytest.mark.skip(reason="requires pyopenjtalk-plus, optional in CI")',
        file=sys.stderr,
    )
    print(
        '  @pytest.mark.skipif(sys.platform == "win32", reason="ONNX RT path mismatch on Windows")',
        file=sys.stderr,
    )
    print(
        '  pytest.skip("Japanese phonemizer not available")',
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
