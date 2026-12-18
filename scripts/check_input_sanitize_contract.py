#!/usr/bin/env python3
"""Every runtime strips control characters before phonemizing, the same way.

Contract: ``docs/spec/input-sanitize-contract.toml``.
Shared cases: ``tests/fixtures/g2p/input_sanitize_cases.json``.

Why this gate exists: #934 (2026-11) added C1 stripping to the Python G2P
and said it matched Rust's ``validate_input``. It did not. The Python helper
ran for ja / en / sv only, the Rust ``validate_input`` had no caller, and no
other runtime stripped anything. A rule each runtime re-implements drifts
unless something reads all of them. This gate checks:

* the fixture follows the rule it pins (``strip_cases`` recomputed from
  ``unicodedata``; every ``dirty`` strips to its ``clean``), and has a word
  for every language the contract lists;
* the fixture's mirrors equal the canonical byte for byte;
* every ``enforced`` runtime has the consumer tests the contract names, and
  each of them reads the fixture;
* every ``enforced`` entry point still calls the runtime's stripping
  function (a call removed later is caught here, not in review);
* every file the contract names is in the pre-commit hook's ``files:``,
  because a hook does not run on a change it does not watch;
* every runtime path listed in ``RUNTIME_PATHS`` of
  ``scripts/cross_runtime_check.py`` (the table /check-cross-runtime prints)
  maps to a runtime of the contract (``[coverage]``), so a runtime added
  there fails here until it strips too.

Every runtime is ``enforced``. The rollout status ``pending`` is gone: a
runtime that stops stripping is an error, not a note.

Exit codes: 0 = no violations, 1 = at least one violation.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
import unicodedata
from pathlib import Path


# Files this gate reads (Issue #1053). The trigger-coverage gate requires the
# hook's files: and the paths: of each workflow that runs this gate to match
# them, and the gate-inputs audit test runs this script and fails on a
# tracked file it opens that is not declared here.
INPUTS = (
    "toml:docs/spec/input-sanitize-contract.toml",
    # The gate checks that its own hook's files: lists every contract path.
    ".pre-commit-config.yaml",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = "docs/spec/input-sanitize-contract.toml"
FIXTURE_NAME = "input_sanitize_cases"
HOOK_ID = "input-sanitize-contract"
STATUSES = ("enforced",)
# /check-cross-runtime prints its runtime table from this script. The table
# used to be a ``declare -A`` block in the skill, which bash 3.2 and zsh cannot
# run (Issue #1029). Read with ``ast``, not imported: the gate runs on a bare
# setup-python.
PATHS_SOURCE = "scripts/cross_runtime_check.py"
PATHS_NAME = "RUNTIME_PATHS"


def strip(text: str, keep: str, to_space: str = "") -> str:
    """The contract's rule for Unicode Cc: keep *keep*, turn *to_space* into a
    space, drop the rest."""
    return "".join(
        " " if ch in to_space else ch
        for ch in text
        if unicodedata.category(ch) != "Cc" or ch in keep or ch in to_space
    )


def _hook_files_regex(root: Path) -> re.Pattern[str] | None:
    """Return the ``files:`` regex of the hook, or None without a config.

    Parsed by line instead of with PyYAML so the gate runs on a bare
    ``setup-python`` (lint-gates installs nothing but pytest).
    """
    config = root / ".pre-commit-config.yaml"
    if not config.exists():
        return None
    in_hook = False
    for line in config.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id:"):
            in_hook = stripped.split(":", 1)[1].strip() == HOOK_ID
            continue
        if in_hook and stripped.startswith("files:"):
            return re.compile(stripped.split(":", 1)[1].strip())
    return re.compile(r"(?!)")  # configured repo without the hook: nothing is watched


def _check_fixture(
    root: Path, fixture: dict, keep: str, to_space: str, languages: list[str]
) -> list[str]:
    errors: list[str] = []
    canonical = fixture.get("canonical", "")
    path = root / canonical
    if not path.exists():
        return [f"{CONTRACT}: fixture {canonical} does not exist"]
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = path.read_bytes()

    for mirror in fixture.get("mirrors", []):
        mpath = root / mirror
        if not mpath.exists():
            errors.append(f"{mirror}: mirror of {canonical} is missing")
        elif mpath.read_bytes() != raw:
            errors.append(f"{mirror}: differs from {canonical} (copy the canonical)")

    for case in data.get("strip_cases", []):
        want = strip(case["input"], keep, to_space)
        if case["expected"] != want:
            errors.append(
                f"{canonical}: strip_cases[{case['name']}] expects "
                f"{case['expected']!r}, the rule gives {want!r}"
            )

    for group in ("word_cases", "pipeline_cases"):
        for case in data.get(group, []):
            label = case.get("language") or case.get("name")
            if strip(case["dirty"], keep, to_space) != case["clean"]:
                errors.append(
                    f"{canonical}: {group}[{label}] dirty does not strip to clean"
                )

    have = {case["language"] for case in data.get("word_cases", [])}
    for lang in languages:
        if lang not in have:
            errors.append(
                f"{canonical}: no word_cases entry for language '{lang}' "
                f"(add a word for every language in {CONTRACT})"
            )
    return errors


def _check_runtime(root: Path, runtime: dict) -> list[str]:
    name = runtime.get("name", "?")
    status = runtime.get("status")
    if status not in STATUSES:
        return [f"{CONTRACT}: runtime {name} has status {status!r}, expected one of {STATUSES}"]
    if status != "enforced":
        return []

    errors: list[str] = []
    tests = runtime.get("consumer_tests", [])
    if not tests:
        errors.append(f"{CONTRACT}: runtime {name} is enforced but lists no consumer_tests")
    for test in tests:
        tpath = root / test
        if not tpath.exists():
            errors.append(f"{test}: consumer test of {name} does not exist")
        elif FIXTURE_NAME not in tpath.read_text(encoding="utf-8"):
            errors.append(f"{test}: consumer test of {name} does not read {FIXTURE_NAME}")

    for entry in runtime.get("entry_points", []):
        epath = root / entry["file"]
        call = re.compile(rf"\b{re.escape(entry['calls'])}\s*\(")
        if not epath.exists():
            errors.append(f"{entry['file']}: entry point of {name} does not exist")
        elif not call.search(epath.read_text(encoding="utf-8")):
            errors.append(
                f"{entry['file']}: entry point of {name} no longer calls {entry['calls']}()"
            )
    return errors


def _paths_value(tree: ast.Module) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        else:
            continue
        if PATHS_NAME in names and node.value is not None:
            return node.value
    return None


def _read_rows(root: Path) -> tuple[list[str], list[str]] | None:
    """Return (paths, unreadable rows) of ``RUNTIME_PATHS`` in
    ``scripts/cross_runtime_check.py``, or None without that file. Both lists
    are empty when the list itself is missing or the file does not parse.

    Each row must be a literal ``("label", "path")`` pair."""
    source = root / PATHS_SOURCE
    if not source.exists():
        return None
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except SyntaxError:
        return [], []
    value = _paths_value(tree)
    if not isinstance(value, (ast.List, ast.Tuple)):
        return [], []
    paths: list[str] = []
    bad: list[str] = []
    for row in value.elts:
        try:
            label, path = ast.literal_eval(row)
        except (ValueError, TypeError, SyntaxError):
            bad.append(ast.unparse(row))
            continue
        if isinstance(label, str) and isinstance(path, str):
            paths.append(path)
        else:
            bad.append(ast.unparse(row))
    return paths, bad


def runtime_paths(root: Path) -> list[str]:
    """Return the paths of ``RUNTIME_PATHS`` ([] without the script)."""
    rows = _read_rows(root)
    return rows[0] if rows else []


def _check_coverage(root: Path, contract: dict) -> list[str]:
    coverage = contract.get("coverage", {})
    rows = _read_rows(root)
    if rows is None:
        # A repository without the script and without [coverage] has nothing
        # to compare. With [coverage], a moved or renamed script would switch
        # the check off silently.
        return [f"{PATHS_SOURCE} does not exist; [coverage] in {CONTRACT} reads it"] if coverage else []
    paths, bad = rows
    errors = [
        f"{PATHS_SOURCE}: unreadable {PATHS_NAME} row (write a literal "
        f'("label", "path") pair): {row}'
        for row in bad
    ]
    if not paths and not bad:
        return [f"{PATHS_SOURCE}: no readable '{PATHS_NAME} = [...]' list of literal pairs"]
    names = {r.get("name") for r in contract.get("runtime", [])}
    for path in paths:
        if path not in coverage:
            errors.append(
                f"{path}: a runtime path of {PATHS_SOURCE} with no [coverage] row in "
                f"{CONTRACT} (name the runtime that strips its input)"
            )
    for path, name in coverage.items():
        if name not in names:
            errors.append(f"{CONTRACT}: [coverage] {path} names unknown runtime {name!r}")
        if path not in paths:
            errors.append(
                f"{CONTRACT}: [coverage] {path} is not a runtime path of {PATHS_SOURCE} "
                "(remove the row, or fix the path)"
            )
    return errors


def _contract_paths(contract: dict) -> list[str]:
    fixture = contract.get("fixture", {})
    paths = [CONTRACT, PATHS_SOURCE, fixture.get("canonical", ""), *fixture.get("mirrors", [])]
    for runtime in contract.get("runtime", []):
        paths += runtime.get("consumer_tests", [])
        paths += [e["file"] for e in runtime.get("entry_points", [])]
    return [p for p in paths if p]


def check(root: Path) -> list[str]:
    """Return one message per violation; empty when the contract holds."""
    cpath = root / CONTRACT
    if not cpath.exists():
        return [f"{CONTRACT} does not exist"]
    contract = tomllib.loads(cpath.read_text(encoding="utf-8"))
    rule = contract.get("rule", {})
    keep = "".join(rule.get("keep", []))
    to_space = "".join(rule.get("to_space", []))
    fixture = contract.get("fixture", {})

    errors = _check_fixture(
        root, fixture, keep, to_space, fixture.get("languages", [])
    )
    for runtime in contract.get("runtime", []):
        errors += _check_runtime(root, runtime)
    errors += _check_coverage(root, contract)

    files = _hook_files_regex(root)
    if files is not None:
        for path in _contract_paths(contract):
            if path == PATHS_SOURCE and not (root / PATHS_SOURCE).exists():
                continue
            if not files.match(path):
                errors.append(
                    f"{path}: not in the files: of the {HOOK_ID} pre-commit hook, "
                    "so a change to it never runs this gate"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    errors = check(args.root)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print("input-sanitize contract: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
