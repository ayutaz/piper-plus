#!/usr/bin/env python3
"""Shared checks for the ``[[consumers]]`` and known-difference rows of contracts.

A contract (``docs/spec/*.toml``) states a rule; its consumers are the tests
that hold each runtime to it. Before this module every gate had its own list
of runtimes and its own idea of a consumer, and most of them only asked
whether a test file contained the fixture's name. pt-PT passed every gate
while five runtimes' entry points never reached the EU phonemizer (#1399).

``check_consumers`` reads the ``[[consumers]]`` rows of a contract and checks:

* there is at least one row, and every runtime of
  ``scripts/runtime_registry.py`` has exactly one row (a row may name several
  runtimes), so a runtime added there fails every contract until it is
  accounted for;
* ``status`` is ``covered``, ``n/a`` or ``gap``; ``n/a`` and ``gap`` need a
  ``reason``; ``issue`` is optional (an open issue about the same thing) and
  checked when written; ``n/a`` names no test;
* a ``covered`` row names its test files and the entry points they must call.
  Each file exists and declares a test; together they read the fixture (a
  path literal in code) and call every entry point (``name(``,
  ``name::<T>(``, ``name!(`` in code: a comment, a docstring or a message
  that mentions it does not count, nor does a definition of that name --
  ``def`` / ``fn`` / ``func`` / ``function`` / ``fun``, a JS method
  ``name(...) {``, a C-family ``Type name(...) {``), and contain every ``literals`` value as
  a string literal (``"pt-PT"`` passed to the entry point);
* a ``gap`` row's tests, when it names them, still read the fixture; when
  they already call every entry point the gap is closed and the row must say
  ``covered``.

``check_known_differences`` checks every known difference, skip,
exception, drift and deferred item of a contract (the keys of
``KNOWN_DIFFERENCE_KEYS``, at any depth, inside tables and array rows): each
has a ``reason``, so a difference is a written decision, not a value pinned
with no word (#1093). A ``[[known_differences]]`` / ``[[known_divergences]]``
/ ``[[drift]]`` row may also name an ``issue`` or an ``until`` date; both are
checked when written.

Row schema: ``docs/spec/_template-contract.toml``. Gate:
``scripts/check_contract_consumers.py``.
"""

from __future__ import annotations

import ast
import datetime
import re
from dataclasses import dataclass
from pathlib import Path

from gate_source import (
    count_test_functions,
    names_path_literal,
    string_literals,
    strip_comments_and_strings,
)


REGISTRY = "scripts/runtime_registry.py"
REGISTRY_LISTS = ("RUNTIME_PATHS",)
TEMPLATE = "docs/spec/_template-contract.toml"
STATUSES = ("covered", "n/a", "gap")
ROW_KEYS = frozenset(
    {
        "runtime",
        "status",
        "test",
        "entry_points",
        "literals",
        "fixture",
        "reason",
        "issue",
        "note",
    }
)
# Tables / arrays whose entries describe where a runtime or a value departs
# from the rule. Every entry carries a reason. Found at any depth, inside
# tables and inside array rows alike.
KNOWN_DIFFERENCE_KEYS = frozenset(
    {
        "known_differences",
        "known_divergences",
        "divergent_cases",
        "drift",
        "skips",
        "exceptions",
        "exemptions",
        "limitations",
        "deferred",
        "divergence_justification",
    }
)
# Of those, the row arrays whose ``issue`` / ``until`` / ``runtime`` are
# checked when written (both are optional: name an issue only when an open
# one is about the same thing; openjtalk-version-known-drift.toml's [[drift]]
# rows need an issue from their own gate).
STRICT_KNOWN_DIFFERENCE_KEYS = frozenset(
    {"known_differences", "known_divergences", "drift"}
)
_ISSUE_STR = re.compile(r"^(#\d+|https://github\.com/\S+/(issues|pull)/\d+)$")


@dataclass(frozen=True)
class Runtime:
    label: str
    path: str


# ------------------------------------------------------------------ registry


def _list_value(tree: ast.Module, name: str) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        else:
            continue
        if name in names and node.value is not None:
            return node.value
    return None


def read_registry(
    root: Path, names: tuple[str, ...] = REGISTRY_LISTS
) -> tuple[list[Runtime], list[str]]:
    """Return (runtimes, errors) of the literal lists ``names`` in the registry.

    Read with ``ast``: the gates run on a bare ``setup-python``, and a row
    that is not a literal ``("label", "path")`` pair is an error, not a row
    silently skipped.
    """
    path = root / REGISTRY
    if not path.exists():
        return [], [f"{REGISTRY} does not exist"]
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return [], [f"{REGISTRY}: {exc}"]
    runtimes: list[Runtime] = []
    errors: list[str] = []
    for name in names:
        value = _list_value(tree, name)
        if not isinstance(value, (ast.List, ast.Tuple)):
            errors.append(f"{REGISTRY}: no literal '{name} = [...]' list")
            continue
        for row in value.elts:
            try:
                label, prefix = ast.literal_eval(row)
            except (ValueError, TypeError, SyntaxError):
                errors.append(
                    f'{REGISTRY}: unreadable {name} row (write a literal ("label", "path") pair): {ast.unparse(row)}'
                )
                continue
            if isinstance(label, str) and isinstance(prefix, str):
                runtimes.append(Runtime(label, prefix))
            else:
                errors.append(f"{REGISTRY}: unreadable {name} row: {ast.unparse(row)}")
    if not runtimes and not errors:
        errors.append(f"{REGISTRY}: lists no runtime")
    labels = [r.label for r in runtimes]
    for label in sorted({x for x in labels if labels.count(x) > 1}):
        errors.append(f"{REGISTRY}: runtime label {label!r} appears more than once")
    return runtimes, errors


# ----------------------------------------------------------------- consumers


def _as_list(value: object) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _valid_issue(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, str) and bool(_ISSUE_STR.match(value))


def _call_pattern(name: str) -> re.Pattern[str]:
    # ``name(``, ``name::<T>(`` (Rust turbofish), ``name<T>(`` (C# / Swift /
    # Kotlin generics), ``name!(`` (Rust macro). A leading ``.`` / ``::`` is
    # fine (method, path); a longer identifier is not.
    return re.compile(rf"(?<![\w$]){re.escape(name)}\s*(?:!|::<[^()]*>|<[^()]*>)?\s*\(")


# A definition of the entry point in the test (a stub, a helper of the same
# name) is not a call: "the part exists but nobody calls it" is exactly what
# the consumer check is for.
_DEF_KEYWORDS = frozenset({"def", "fn", "func", "function", "fun"})
_GO_RECEIVER = re.compile(r"\bfunc\s*\([^()]*\)\s*$")
_C_FAMILY = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cs", ".java"})
_JS_FAMILY = frozenset({".js", ".mjs", ".cjs", ".ts"})
# Words that come before a call, never before the name of a definition.
_CALL_WORDS = frozenset(
    {
        "return",
        "new",
        "await",
        "throw",
        "else",
        "case",
        "co_return",
        "co_await",
        "yield",
        "in",
        "is",
        "as",
        "sizeof",
        "typeof",
        "delete",
        "not",
        "and",
        "or",
        "if",
        "while",
        "switch",
        "using",
        "do",
        "goto",
    }
)
_PREV_WORD = re.compile(r"(\w+)\s*$")
# The whitespace before ``::`` belongs to the template argument when there is
# one, so no two ``\s*`` can match the same spaces (CodeQL py/redos: the
# earlier ``\w+\s*(?:<...>)?\s*::`` backtracked exponentially on "0 ::0 ::0...").
_QUALIFIERS = re.compile(r"(?:\w+\s*(?:<[^<>]*>\s*)?::\s*)+$")
_TYPE_END = re.compile(r"[\w>*&\]]\s*$")


def _after_paren(code: str, open_at: int) -> str:
    """Code after the parenthesis that closes the one at ``open_at``."""
    depth = 0
    for i in range(open_at, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return code[i + 1 : i + 200]
    return ""


def _is_definition(code: str, match: re.Match[str], suffix: str) -> bool:
    before = code[code.rfind("\n", 0, match.start()) + 1 : match.start()].rstrip()
    if before.endswith((".", "->", "?.")):
        # ``obj.name(`` / ``ptr->name(``: a member access is a call (a JS
        # method definition has no receiver).
        return False
    # ``ns::name(`` is a call; ``Type Class::name(`` is a C++ definition. Drop
    # the qualifier chain and judge by what is left.
    before = _QUALIFIERS.sub("", before).rstrip()
    word = _PREV_WORD.search(before)
    if word and word.group(1) in _DEF_KEYWORDS:
        return True
    if _GO_RECEIVER.search(before):
        return True
    after = _after_paren(code, match.end() - 1)
    if suffix in _JS_FAMILY:
        # Method shorthand / class method: ``name(args) {``.
        return bool(re.match(r"\s*\{", after))
    if suffix in _C_FAMILY:
        # ``Type name(args) {`` / ``=> expr;`` / a C / C++ declaration ``;``.
        if not _TYPE_END.search(before) or (word and word.group(1) in _CALL_WORDS):
            return False
        ends = r"\{|=>|;" if suffix not in (".cs", ".java") else r"\{|=>"
        return bool(
            re.match(
                rf"\s*(?:(?:const|override|noexcept|final)\b\s*)*(?:{ends})", after
            )
        )
    return False


def _calls(code: str, name: str, suffix: str) -> bool:
    """True when code calls ``name`` at least once outside a definition."""
    return any(
        not _is_definition(code, m, suffix) for m in _call_pattern(name).finditer(code)
    )


@dataclass
class _Read:
    errors: list[str]
    reads_fixture: bool
    calls: set[str]
    literals: set[str]


def _read_tests(
    root: Path,
    where: str,
    tests: list,
    fixture: str | None,
    entries: list,
    literals: list,
) -> _Read:
    errors: list[str] = []
    reads = fixture is None
    calls: set[str] = set()
    found: set[str] = set()
    basename = fixture.rsplit("/", 1)[-1] if fixture else None
    for rel in tests:
        if not isinstance(rel, str):
            errors.append(f"{where}: test must be a path string, got {rel!r}")
            continue
        path = root / rel
        if not path.is_file():
            errors.append(f"{where}: test {rel} does not exist")
            continue
        text = path.read_text(encoding="utf-8")
        try:
            declared = count_test_functions(text, path.suffix)
        except ValueError as exc:
            errors.append(f"{where}: {rel}: {exc}")
            continue
        if declared == 0:
            errors.append(f"{where}: {rel} declares no test in code")
        if basename and names_path_literal(text, path.suffix, basename):
            reads = True
        code = strip_comments_and_strings(text, path.suffix)
        calls |= {
            e for e in entries if isinstance(e, str) and _calls(code, e, path.suffix)
        }
        bodies = set(string_literals(text, path.suffix))
        found |= {lit for lit in literals if lit in bodies}
    return _Read(errors, reads, calls, found)


def _row_problems(
    root: Path, where: str, row: dict, status: str, fixture: str | None
) -> list[str]:
    errors: list[str] = []
    tests = _as_list(row.get("test"))
    entries = _as_list(row.get("entry_points"))
    literals = _as_list(row.get("literals"))
    reason = row.get("reason")
    if status in ("n/a", "gap") and not (isinstance(reason, str) and reason.strip()):
        errors.append(f"{where}: status {status!r} needs a reason")
    if "issue" in row and not _valid_issue(row["issue"]):
        errors.append(f'{where}: issue must be a number or "#N", got {row["issue"]!r}')
    if status == "n/a":
        if tests or entries or literals:
            errors.append(
                f"{where}: an n/a row names no test, entry_points or literals"
            )
        return errors
    if status == "covered":
        if not tests:
            errors.append(f"{where}: a covered row names no test")
        if not entries:
            errors.append(
                f"{where}: a covered row names no entry_points (the production entry its test calls)"
            )
    if not tests:
        return errors
    read = _read_tests(root, where, tests, fixture, entries, literals)
    errors += read.errors
    if not read.reads_fixture:
        errors.append(
            f"{where}: {', '.join(map(str, tests))} does not read {fixture} "
            "(no path literal in code; comments and messages do not count)"
        )
    if status == "covered":
        for entry in entries:
            if entry not in read.calls:
                errors.append(
                    f"{where}: {', '.join(map(str, tests))} does not call {entry}() in code"
                )
        for lit in literals:
            if lit not in read.literals:
                errors.append(
                    f"{where}: {', '.join(map(str, tests))} has no {lit!r} string literal in code"
                )
    elif status == "gap" and entries and not read.errors and read.reads_fixture:
        if set(entries) <= read.calls and set(literals) <= read.literals:
            errors.append(
                f"{where}: the tests already call {', '.join(entries)}; the gap is closed, "
                'set status = "covered"'
            )
    return errors


def check_consumers(
    root: Path,
    contract_rel: str,
    contract: dict,
    *,
    runtimes: list[Runtime] | None = None,
    key: str = "consumers",
) -> list[str]:
    """Return one message per problem with the contract's ``[[consumers]]``."""
    if runtimes is None:
        runtimes, errors = read_registry(root)
        if errors:
            return errors
    rows = contract.get(key)
    if isinstance(rows, dict):
        return [
            f"{contract_rel}: [{key}] is a table; write one [[{key}]] row per runtime ({TEMPLATE})"
        ]
    if not rows:
        return [
            f"{contract_rel}: no [[{key}]] rows (a contract with zero consumers checks nothing)"
        ]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        return [f"{contract_rel}: [[{key}]] must be an array of tables"]

    default_fixture = contract.get("consumer_defaults", {}).get("fixture")
    known = {r.label: r for r in runtimes}
    seen: dict[str, int] = {}
    errors: list[str] = []
    for i, row in enumerate(rows):
        labels = _as_list(row.get("runtime"))
        where = f"{contract_rel}: [[{key}]][{i}] ({', '.join(map(str, labels)) or '?'})"
        for extra in sorted(set(row) - ROW_KEYS):
            errors.append(
                f"{where}: unknown key {extra!r} (allowed: {', '.join(sorted(ROW_KEYS))})"
            )
        if not labels:
            errors.append(f"{where}: names no runtime")
        for label in labels:
            if label not in known:
                errors.append(
                    f"{where}: unknown runtime {label!r} (labels come from {REGISTRY})"
                )
            elif label in seen:
                errors.append(
                    f"{where}: runtime {label!r} has more than one row (also row {seen[label]})"
                )
            else:
                seen[label] = i
        status = row.get("status")
        if status not in STATUSES:
            errors.append(
                f"{where}: status {status!r}, expected one of {', '.join(STATUSES)}"
            )
            continue
        fixture = row.get("fixture", default_fixture)
        errors += _row_problems(root, where, row, status, fixture)
    for runtime in runtimes:
        if runtime.label not in seen:
            errors.append(
                f"{contract_rel}: no [[{key}]] row for runtime {runtime.label!r} ({runtime.path}); "
                'add one with status "covered", "n/a" (reason) or "gap" (reason, issue)'
            )
    return errors


# --------------------------------------------------------- known differences


def _reason_ok(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_kd_rows(
    where: str, rows: list, *, strict: bool, labels: set[str] | None
) -> list[str]:
    errors: list[str] = []
    for i, row in enumerate(rows):
        at = f"{where}[{i}]"
        if not isinstance(row, dict):
            errors.append(
                f"{at}: write each entry as a table with a reason, not {type(row).__name__}"
            )
            continue
        if not _reason_ok(row.get("reason")):
            errors.append(f"{at}: has no reason")
        if strict:
            issue, until = row.get("issue"), row.get("until")
            if issue is not None and not _valid_issue(issue):
                errors.append(f'{at}: issue must be a number or "#N", got {issue!r}')
            if until is not None and not isinstance(until, datetime.date):
                errors.append(
                    f"{at}: until must be a TOML date (YYYY-MM-DD), got {until!r}"
                )
            if labels is not None:
                for label in _as_list(row.get("runtime")):
                    if label not in labels:
                        errors.append(
                            f"{at}: unknown runtime {label!r} (labels come from {REGISTRY})"
                        )
    return errors


def _check_kd_table(where: str, table: dict) -> list[str]:
    if _reason_ok(table.get("reason")):
        return []
    values = {k: v for k, v in table.items() if k != "reasons"}
    if values and all(isinstance(v, dict) for v in values.values()):
        # [exceptions.<name>] sub-tables: each is one exception.
        return [
            f"{where}.{name}: has no reason"
            for name, sub in values.items()
            if not _reason_ok(sub.get("reason"))
        ]
    reasons = table.get("reasons")
    if not isinstance(reasons, dict):
        return [
            f'{where}: has no reason (add reason = "...", or reasons = {{ <key> = "..." }} for each entry)'
        ]
    return [
        f"{where}: {name} has no entry in reasons"
        for name in values
        if not _reason_ok(reasons.get(name))
    ]


def check_known_differences(
    contract_rel: str, contract: dict, *, labels: set[str] | None = None
) -> list[str]:
    """Every known difference / skip / exception of the contract has a reason."""
    errors: list[str] = []

    def walk(node: dict, prefix: str) -> None:
        for key, value in node.items():
            where = f"{prefix}.{key}" if prefix else key
            if key in KNOWN_DIFFERENCE_KEYS:
                at = f"{contract_rel}: {where}"
                strict = key in STRICT_KNOWN_DIFFERENCE_KEYS
                if isinstance(value, list):
                    errors.extend(
                        _check_kd_rows(at, value, strict=strict, labels=labels)
                    )
                elif isinstance(value, dict) and not strict:
                    errors.extend(_check_kd_table(at, value))
                else:
                    errors.append(
                        f"{at}: write it as [[{key}]] rows, each with a reason"
                    )
            elif isinstance(value, dict):
                walk(value, where)
            elif isinstance(value, list):
                # [[runtime]] rows may carry their own [[runtime.exceptions]].
                for i, row in enumerate(value):
                    if isinstance(row, dict):
                        walk(row, f"{where}[{i}]")

    walk(contract, "")
    return errors
