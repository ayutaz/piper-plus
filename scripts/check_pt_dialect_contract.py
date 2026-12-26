#!/usr/bin/env python3
"""Drift check for docs/spec/pt-dialect-contract.toml.

The contract pins (a) the language-code aliasing pt -> pt-BR and
pt-PT / pt-pt -> pt-PT, (b) the canonical 5 BR↔EU phonological
differences, (c) the runtime mirror files that implement them and (d) the
test of each runtime that reads the parity fixture through its entry point.

Checks:

1. TOML parses and required tables exist.
2. [language_codes] declares both `pt` (BR alias) and `pt-PT` (EU)
    targets; removing either is a backwards-compat break.
3. [[implementation.differences]] contains exactly the 5 documented
    phenomena (palatalisation / final-e / final-s / coda-l / r), and so
    does the parity fixture. Adding a 6th here without test updates
    leaves the gate stale; this script forces an intentional bump.
4. [implementation.phoneme_inventory].new_phonemes lists the EU-only IPA
    characters (ɨ, ɫ) and the PUA contract path resolves.
5. [runtimes]: every file exists and lies under a runtime of the shared
    runtime registry (runtime_registry.py), and every source file of those
    runtimes that defines a BR / EU Portuguese phonemizer is listed. The list of
    mirror files comes from the tree, not from keys written here, so a
    dropped key or a new port that is not listed fails.
6. [[consumers]]: one row per runtime of the registry, checked by the
    shared contract_consumers.check_consumers. A covered row's test reads
    `tests/fixtures/g2p/pt_dialect_parity.json` and calls the runtime's
    entry point in code; a gap row names its issue (#1399: five runtimes'
    entry points never reached the EU phonemizer while every port's
    component test passed). Every test in the tree that reads the fixture
    is named by a row, so a test cannot drop out of the contract.
7. Every covered [[consumers]] row pins every [language_codes] code: its
    `literals` list all five codes (pt, pt-BR, pt-br, pt-PT, pt-pt), or,
    with no `literals`, one of its tests reads this contract (a path literal
    in code) to take the codes from [language_codes]. A row that pinned only
    pt / pt-PT would leave the aliases unchecked at that entry (#1399: the
    TTS entries took pt alone while every port's component test passed).

The deferred EU rules are [[known_differences]] rows; their reason and issue
are checked by the shared gate, check_contract_consumers.py.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from pathlib import Path

from contract_consumers import (
    Runtime,
    check_consumers,
    check_known_differences,
    read_registry,
)
from gate_source import (
    count_test_functions,
    names_path_literal,
    strip_comments_and_strings,
)
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_REL = "docs/spec/pt-dialect-contract.toml"
FIXTURE_REL = "tests/fixtures/g2p/pt_dialect_parity.json"

# Re-exported for the gate's tests.
__all__ = ["Runtime", "check", "check_known_differences", "read_registry"]

# Canonical 5 phenomena, in the order they appear in v2 of the spec.
EXPECTED_PHENOMENA = {
    "t/d palatalisation before unstressed final /e/",
    "Final unstressed -e",
    "Final -s / -z and pre-consonantal -s",
    "Coda /l/",
    "Strong /r/ and word-final r",
}

# EU-only IPA characters that round-trip via PUA mapping.
EXPECTED_NEW_PHONEMES = {"ɨ", "ɫ"}

# A definition (not a use) of a BR or EU Portuguese phonemizer, matched in
# code with comments and strings removed: the classes / structs / types of
# Python, Rust, Go, C# and JS, and the functions of the Python runtime and
# C++.
_PORT_DEFINITION = re.compile(
    r"\b(?:class|struct|type|interface)\s+(?:European)?Portuguese(?:Phonemizer|G2P)\b"
    r"|\b(?:def|fn|func|void)\s+phonemize_(?:european_)?portuguese\b"
)
_SOURCE_SUFFIXES = frozenset(
    {".py", ".rs", ".go", ".cs", ".js", ".mjs", ".ts", ".kt", ".swift"}
    | {".c", ".cc", ".cpp", ".h", ".hpp"}
)
# Build output, dependencies and caches: never a mirror or a consumer test.
_PRUNE_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "build",
        "dist",
        "obj",
        "bin",
        ".gradle",
        ".build",
        "DerivedData",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)
# Gate scripts and their tests name the fixture too; they are not consumers.
_NOT_CONSUMERS = ("scripts/", "tests/scripts/")


def _source_files(root: Path, top: str):
    """Relative paths of the source files under ``top`` (build output pruned)."""
    base = root / top
    if not base.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNE_DIRS)
        for name in sorted(filenames):
            if Path(name).suffix not in _SOURCE_SUFFIXES or name.endswith(".d.ts"):
                continue
            yield (Path(dirpath) / name).relative_to(root).as_posix()


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8", errors="replace")


# ------------------------------------------------------------- [runtimes]


def find_mirror_files(root: Path, registry: list[Runtime]) -> list[str]:
    """Source files of the registry runtimes that define a Portuguese phonemizer."""
    found: set[str] = set()
    for runtime in registry:
        for rel in _source_files(root, runtime.path):
            code = strip_comments_and_strings(_read(root, rel), Path(rel).suffix)
            if _PORT_DEFINITION.search(code):
                found.add(rel)
    return sorted(found)


def check_runtime_files(
    root: Path, runtimes: dict, registry: list[Runtime]
) -> list[str]:
    """[runtimes] lists exactly the mirror files found in the registry runtimes."""
    errors: list[str] = []
    if not runtimes:
        errors.append("[runtimes] table is empty — must list all runtime mirror files")
    listed: set[str] = set()
    for key, rel in sorted(runtimes.items()):
        if not isinstance(rel, str):
            errors.append(f"[runtimes].{key} must be a path string")
            continue
        listed.add(rel)
        if not (root / rel).is_file():
            errors.append(
                f"[runtimes].{key} references missing file: {rel} "
                "(if the file was intentionally moved, update both this contract "
                "and the corresponding fixture-driven runtime test)"
            )
        elif not any(rel.startswith(r.path) for r in registry):
            errors.append(
                f"[runtimes].{key}: {rel} is under no runtime of "
                "the runtime registry (runtime_registry.py)"
            )
    for rel in find_mirror_files(root, registry):
        if rel not in listed:
            errors.append(
                f"{rel} defines a Portuguese phonemizer but [runtimes] does not list it "
                "(add it, so the contract names every port of the BR / EU rules)"
            )
    return errors


# ------------------------------------------------------------ [[consumers]]


def find_parity_tests(root: Path) -> list[str]:
    """Test files that read the parity fixture (a path literal in code)."""
    basename = FIXTURE_REL.rsplit("/", 1)[-1]
    found: list[str] = []
    for rel in _source_files(root, ""):
        if rel.startswith(_NOT_CONSUMERS):
            continue
        text = _read(root, rel)
        if basename not in text:
            continue
        suffix = Path(rel).suffix
        try:
            declares = count_test_functions(text, suffix) > 0
        except ValueError:
            continue
        if declares and names_path_literal(text, suffix, basename):
            found.append(rel)
    return found


def _row_tests(rows: list) -> set[str]:
    named: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        test = row.get("test", [])
        for rel in test if isinstance(test, list) else [test]:
            if isinstance(rel, str):
                named.add(rel)
    return named


def check_consumer_rows(
    root: Path, contract: dict, registry: list[Runtime] | None = None
) -> list[str]:
    """The shared [[consumers]] checks, and no fixture test outside the rows."""
    errors = check_consumers(root, CONTRACT_REL, contract, runtimes=registry)
    rows = contract.get("consumers")
    if not isinstance(rows, list) or not rows:
        return errors
    named = _row_tests(rows)
    for rel in find_parity_tests(root):
        if rel not in named:
            errors.append(
                f"{CONTRACT_REL}: {rel} reads {FIXTURE_REL} but no [[consumers]] row "
                "names it (add it to its runtime's row)"
            )
    return errors


def check_code_literals(root: Path, contract: dict) -> list[str]:
    """Each covered row pins every [language_codes] code (check 7)."""
    codes = list(contract.get("language_codes", {}))
    rows = contract.get("consumers")
    if not codes or not isinstance(rows, list):
        return []
    contract_name = CONTRACT_REL.rsplit("/", 1)[-1]
    errors: list[str] = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("status") != "covered":
            continue
        labels = row.get("runtime")
        label = ", ".join(labels) if isinstance(labels, list) else str(labels)
        where = f"{CONTRACT_REL}: [[consumers]][{i}] ({label})"
        literals = row.get("literals")
        if literals:
            listed = set(literals) if isinstance(literals, list) else {literals}
            absent = [code for code in codes if code not in listed]
            if absent:
                errors.append(
                    f"{where}: literals do not name the [language_codes] code(s) "
                    f"{absent} (list all of them, so the entry is held to every code)"
                )
            continue
        tests = row.get("test", [])
        tests = tests if isinstance(tests, list) else [tests]
        reads_contract = False
        for rel in tests:
            if not isinstance(rel, str) or not (root / rel).is_file():
                continue
            if names_path_literal(_read(root, rel), Path(rel).suffix, contract_name):
                reads_contract = True
                break
        if not reads_contract:
            errors.append(
                f"{where}: names no literals and no test of it reads {contract_name}; "
                "list every [language_codes] code in literals"
            )
    return errors


# ----------------------------------------------------------------- the rest


def _check_rule(root: Path, contract: dict) -> list[str]:
    errors: list[str] = []
    codes = contract.get("language_codes", {})
    if codes.get("pt") != "pt-BR":
        errors.append(
            f"[language_codes].pt must resolve to 'pt-BR' (got {codes.get('pt')!r})"
        )
    if codes.get("pt-PT") != "pt-PT":
        errors.append(
            f"[language_codes].pt-PT must resolve to 'pt-PT' (got {codes.get('pt-PT')!r})"
        )
    if codes.get("pt-pt") != "pt-PT":
        errors.append(
            f"[language_codes].pt-pt must resolve to 'pt-PT' for case insensitivity "
            f"(got {codes.get('pt-pt')!r})"
        )

    impl = contract.get("implementation", {})
    differences = impl.get("differences", [])
    phenomena = {d.get("phenomenon") for d in differences if isinstance(d, dict)}
    missing = EXPECTED_PHENOMENA - phenomena
    extra = phenomena - EXPECTED_PHENOMENA
    if missing:
        errors.append(
            f"[[implementation.differences]] missing canonical phenomenon/phenomena: {sorted(missing)}"
        )
    if extra:
        errors.append(
            f"[[implementation.differences]] introduces undocumented phenomenon/phenomena: "
            f"{sorted(extra)} — bump EXPECTED_PHENOMENA in scripts/check_pt_dialect_contract.py "
            "if intentional"
        )
    for i, diff in enumerate(differences):
        if not isinstance(diff, dict):
            continue
        for field in ("phenomenon", "br", "eu", "mechanism"):
            if field not in diff:
                errors.append(f"differences[{i}] missing required field {field!r}")

    new_phonemes = set(impl.get("phoneme_inventory", {}).get("new_phonemes", []))
    if new_phonemes != EXPECTED_NEW_PHONEMES:
        errors.append(
            f"[implementation.phoneme_inventory].new_phonemes={sorted(new_phonemes)} "
            f"!= expected {sorted(EXPECTED_NEW_PHONEMES)} — these are required for the "
            "PUA contract to round-trip EU phonology"
        )
    pua_path = impl.get("phoneme_inventory", {}).get("pua_contract")
    if pua_path and not (root / pua_path).exists():
        errors.append(
            f"[implementation.phoneme_inventory].pua_contract references missing file: {pua_path}"
        )
    return errors


def _check_fixture(root: Path) -> list[str]:
    """The parity fixture covers exactly the 5 contracted phenomena.

    Without this a phenomenon could be added to the contract while the
    fixture lags behind, with zero coverage for the new rule.
    """
    fixture = root / FIXTURE_REL
    if not fixture.exists():
        return [
            f"parity fixture missing: {FIXTURE_REL} "
            "(required by per-runtime BR/EU tests, e.g. "
            "src/python_run/tests/test_pt_dialect_parity.py)"
        ]
    try:
        parity = json.loads(fixture.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"parity fixture failed to parse: {exc}"]
    fixture_phenomena = {tc.get("phenomenon") for tc in parity.get("test_cases", [])}
    if fixture_phenomena == EXPECTED_PHENOMENA:
        return []
    return [
        f"parity fixture phenomena drift: "
        f"missing={sorted(EXPECTED_PHENOMENA - fixture_phenomena)}, "
        f"extra={sorted(fixture_phenomena - EXPECTED_PHENOMENA)} "
        f"(fixture: {FIXTURE_REL})"
    ]


def check_contract(
    root: Path, contract: dict, registry: list[Runtime] | None = None
) -> list[str]:
    if registry is None:
        registry, registry_errors = read_registry(root)
        if registry_errors:
            return registry_errors
    errors: list[str] = []
    for table in ("meta", "language_codes", "implementation", "runtimes"):
        if table not in contract:
            errors.append(f"missing required table [{table}]")
    if "parity_tests" in contract:
        errors.append(
            "[parity_tests] is replaced by [[consumers]] rows "
            "(see the contract template, _template-contract.toml)"
        )
    errors.extend(_check_rule(root, contract))
    runtimes = contract.get("runtimes", {})
    if isinstance(runtimes, dict):
        errors.extend(check_runtime_files(root, runtimes, registry))
    else:
        errors.append("[runtimes] must be a table of path strings")
    errors.extend(check_consumer_rows(root, contract, registry))
    errors.extend(check_code_literals(root, contract))
    errors.extend(_check_fixture(root))
    return errors


def check(root: Path = REPO_ROOT) -> list[str]:
    path = root / CONTRACT_REL
    if not path.exists():
        return [f"contract missing: {CONTRACT_REL}"]
    return check_contract(root, tomllib.loads(path.read_text(encoding="utf-8")))


def main() -> int:
    errors = check(REPO_ROOT)
    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1
    contract = tomllib.loads((REPO_ROOT / CONTRACT_REL).read_text(encoding="utf-8"))
    print(
        f"OK: pt-dialect-contract.toml — {len(EXPECTED_PHENOMENA)} phenomena, "
        f"{len(contract.get('runtimes', {}))} runtime mirror(s), "
        f"{len(contract.get('consumers', []))} [[consumers]] row(s), "
        "parity fixture validated"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
